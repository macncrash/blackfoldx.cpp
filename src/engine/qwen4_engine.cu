// M3 40-layer Qwen4-35B-A3B Blackwell CUDA engine:
//  - 8-thread P-core double-buffered parallel weight upload + online W8A16 quantization (<15s cold load)
//  - Full 5-layer DFlash2 speculative decoding with 64K lossless draft lm_head shortlist
//  - Unique-expert grouped NVFP4 MoE verify + zero-snapshot GDN/PLE/QSA verify & commit
//  - Single static CUDA Graph per speculative round (draft -> verify -> accept -> commit -> ctx append)
//  - 100% bit-exact to serial W=1 greedy decode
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

#include "blackfold/dflash2.hpp"
#include "blackfold/dflash2_loader.hpp"
#include "blackfold/parallel_upload.hpp"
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
  // Tiny per-GDN-layer verify buffers for zero-snapshot commit
  DevAlloc v_qkv;  // [B, C] BF16
  DevAlloc v_a;    // [B, NV] BF16
  DevAlloc v_b;    // [B, NV] BF16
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

struct DFlash2LayerWeights {
  const uint16_t* input_norm = nullptr;
  const uint16_t* post_norm = nullptr;
  const uint16_t* attn_conv_base = nullptr;
  qwen4::Weight attn_conv_proj;
  const uint16_t* mlp_conv_base = nullptr;
  qwen4::Weight mlp_conv_proj;
  qwen4::Weight q_proj;
  qwen4::Weight k_proj;
  qwen4::Weight v_proj;
  qwen4::Weight o_proj;
  const uint16_t* q_norm = nullptr;
  const uint16_t* k_norm = nullptr;
  qwen4::Weight gate_proj;
  qwen4::Weight up_proj;
  qwen4::Weight down_proj;
};

struct DFlash2LayerState {
  DevAlloc k_ring;  // [ring_size, kv_heads, head_dim] BF16
  DevAlloc v_ring;  // [ring_size, kv_heads, head_dim] BF16
};

enum class TapMode : int {
  HcMixNext = 0,
  HcMixSame = 1,
  MeanAfter = 2,
};

struct StagedUploadPlan {
  std::vector<UploadJob> raw_jobs;
  std::vector<QuantJob> quant_jobs;
  std::vector<Nvfp4QuantJob> nvfp4_jobs;
  // Keep host-synthesized buffers alive until upload_batch completes
  std::vector<std::vector<uint8_t>> host_keep;

  const void* keep_copy(const void* data, size_t nbytes) {
    std::vector<uint8_t> buf(nbytes);
    if (nbytes > 0) std::memcpy(buf.data(), data, nbytes);
    const void* p = buf.data();
    host_keep.push_back(std::move(buf));
    return p;
  }
};

}  // namespace

struct Qwen4Engine::Impl {
  SafetensorsStore store;
  RuntimeModelConfig cfg;
  Qwen4EngineOptions opts;
  Qwen4Stats stats;

  cudaStream_t stream = nullptr;
  std::vector<DevAlloc> pool;
  std::vector<void*> registered_host_ptrs;

  // Pinned host scalars for low-latency decode & speculative round I/O
  int32_t* h_tok_in = nullptr;
  int32_t* h_tok_out = nullptr;
  int32_t* h_spec_out = nullptr;  // [1 + max_block] int32: [0]=accepted_count, [1..B]=accepted_tokens

  // Static CUDA Graphs
  cudaGraph_t decode_graph = nullptr;
  cudaGraphExec_t decode_graph_exec = nullptr;
  cudaGraph_t spec_graph = nullptr;
  cudaGraphExec_t spec_graph_exec = nullptr;
  cudaGraph_t spec_graph_w4 = nullptr;
  cudaGraphExec_t spec_graph_exec_w4 = nullptr;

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

  Qwen4VisionEncoder vision;
  int32_t rope_delta = 0;

  // Device-resident decode state (for static CUDA Graph replay)
  DevAlloc d_pos;           // [1] int32
  DevAlloc d_rope_delta;    // [1] int32 (post-prefill mRoPE offset for multimodal decode)
  DevAlloc d_ple_hist2;     // [2] int32
  DevAlloc d_mrope_pos;     // [R * 3] int32 (3D mRoPE (T, H, W) per row during multimodal prefill)
  DevAlloc d_vis_slot_idx;  // [R] int32 (index into d_vis_embeds or -1)
  DevAlloc d_vis_embeds;    // [total_vis_tokens, D] BF16 (grown dynamically)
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
  DevAlloc d_logits;      // [B_or_1, vocab] BF16
  DevAlloc d_argmax_id;   // [B_or_1] int32
  DevAlloc d_qsa_ws;
  DevAlloc d_ple_ws;
  DevAlloc d_moe_ws;
  DevAlloc d_gdn_prefill_ws;

  // M3 DFlash2 drafter weights, state, and workspaces
  bool dflash2_ready = false;
  DFlash2ModelFiles df_files;
  DFlash2Config df_cfg;
  int draft_block = 8;
  TapMode tap_mode = TapMode::HcMixNext;
  std::vector<int> tap_layer_slot;  // [L] -> tap slot index or -1
  int num_taps = 0;

  qwen4::Weight df_fc;
  const uint16_t* df_hidden_norm = nullptr;
  const uint16_t* df_norm = nullptr;
  qwen4::Weight df_sel_proj;
  const uint16_t* df_pred_cb = nullptr;
  const uint16_t* df_succ_cb = nullptr;
  std::vector<DFlash2LayerWeights> df_layers;
  std::vector<DFlash2LayerState> df_states;

  // Draft lm_head (either 64K lossless shortlist or target lm_head)
  qwen4::Weight df_lm_head;
  const uint32_t* d_df_shortlist_ids = nullptr;
  int df_head_vocab = 0;

  // Speculative verify + draft buffers
  DevAlloc d_anchor;          // [1] int32
  DevAlloc d_next_anchor;     // [1] int32
  DevAlloc d_spec_out;        // [1 + B] int32: [0]=accepted_count, [1..B]=accepted_tokens
  DevAlloc d_ple_emb;         // [B, 2048] BF16
  DevAlloc d_ple_keys;        // [B, S*D] BF16
  DevAlloc d_ple_vals;        // [B, D] BF16
  DevAlloc d_ple_norm_gated;  // [B, S*D] BF16

  DevAlloc d_taps;           // [R, num_taps * D] BF16
  DevAlloc d_df_ctx_fc;      // [R, D] BF16
  DevAlloc d_df_ctx_h;       // [R, D] BF16
  DevAlloc d_df_ctx_k;       // [R, kv_heads * head_dim] BF16
  DevAlloc d_df_ctx_v;       // [R, kv_heads * head_dim] BF16
  DevAlloc d_df_in_ids;      // [B] int32
  DevAlloc d_df_h;           // [B, D] BF16
  DevAlloc d_df_norm;        // [B, D] BF16
  DevAlloc d_df_dyn;         // [B, 4 * groups] BF16
  DevAlloc d_df_conv_in;     // [B, D] BF16
  DevAlloc d_df_q_raw;       // [B, QH * HD] BF16
  DevAlloc d_df_k_raw;       // [B, KVH * HD] BF16
  DevAlloc d_df_v_raw;       // [B, KVH * HD] BF16
  DevAlloc d_df_q;           // [B, QH * HD] BF16
  DevAlloc d_df_k_blk;       // [B, KVH * HD] BF16
  DevAlloc d_df_v_blk;       // [B, KVH * HD] BF16
  DevAlloc d_df_attn_out;    // [B, QH * HD] BF16
  DevAlloc d_df_attn_part;   // sliding_gqa_partial_bytes
  DevAlloc d_df_o_out;       // [B, D] BF16
  DevAlloc d_df_gate;        // [B, inter] BF16
  DevAlloc d_df_up;          // [B, inter] BF16
  DevAlloc d_df_act;         // [B, inter] BF16
  DevAlloc d_df_final;       // [B-1, D] BF16
  DevAlloc d_df_logits;      // [B-1, df_head_vocab] BF16
  DevAlloc d_df_uvals;       // [B-1, top_k] FP32
  DevAlloc d_df_uids;        // [B-1, top_k] uint32
  DevAlloc d_df_hsel;        // [B-1, rank] BF16

  qwen4::QsaConfig qsa_cfg;

  ~Impl() {
    if (spec_graph_exec_w4) cudaGraphExecDestroy(spec_graph_exec_w4);
    if (spec_graph_w4) cudaGraphDestroy(spec_graph_w4);
    if (spec_graph_exec) cudaGraphExecDestroy(spec_graph_exec);
    if (spec_graph) cudaGraphDestroy(spec_graph);
    if (decode_graph_exec) cudaGraphExecDestroy(decode_graph_exec);
    if (decode_graph) cudaGraphDestroy(decode_graph);
    if (stream) {
      cudaStreamSynchronize(stream);
      cudaStreamDestroy(stream);
      stream = nullptr;
    }
    if (h_tok_in) cudaFreeHost(h_tok_in);
    if (h_tok_out) cudaFreeHost(h_tok_out);
    if (h_spec_out) cudaFreeHost(h_spec_out);
    for (void* p : registered_host_ptrs) {
      cudaHostUnregister(p);
    }
  }

  template <typename T>
  const T* stage_raw(const void* src, size_t bytes, bool copy_host, StagedUploadPlan& plan,
                     std::string& err) {
    DevAlloc a;
    if (!a.alloc(bytes, err)) return nullptr;
    const T* p = static_cast<const T*>(a.ptr);
    if (bytes > 0) {
      const void* hsrc = copy_host ? plan.keep_copy(src, bytes) : src;
      plan.raw_jobs.push_back(UploadJob{hsrc, a.ptr, bytes});
    }
    stats.device_weight_bytes += bytes;
    pool.push_back(std::move(a));
    return p;
  }

  const uint16_t* stage_bf16_tensor(const SafetensorsStore& st, const std::string& key,
                                    StagedUploadPlan& plan, std::string& err) {
    const TensorView* tv = st.find(key);
    if (!tv) {
      err = "missing tensor: " + key;
      return nullptr;
    }
    if (tv->dtype != DType::BF16) {
      err = "expected BF16 for " + key;
      return nullptr;
    }
    return stage_raw<uint16_t>(tv->data, tv->nbytes, /*copy_host=*/false, plan, err);
  }

  const float* stage_as_f32(const SafetensorsStore& st, const std::string& key, bool add_one,
                            StagedUploadPlan& plan, std::string& err) {
    const TensorView* tv = st.find(key);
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
    return stage_raw<float>(tmp.data(), count * sizeof(float), /*copy_host=*/true, plan, err);
  }

  bool stage_linear_tv(const TensorView* w, const SafetensorsStore& st, const std::string& prefix,
                       qwen4::Weight& out, bool allow_w8a16, bool allow_nvfp4,
                       StagedUploadPlan& plan, std::string& err) {
    if (!w) {
      err = "missing weight: " + prefix + ".weight";
      return false;
    }
    if (w->dtype == DType::BF16) {
      if (allow_nvfp4 && w->shape.size() == 2 && w->shape[0] >= 64 && w->shape[1] >= 256 &&
          (w->shape[1] % 16) == 0) {
        const int n = static_cast<int>(w->shape[0]);
        const int k = static_cast<int>(w->shape[1]);
        DevAlloc aq, asc;
        if (!aq.alloc(static_cast<size_t>(n) * (k / 2), err) ||
            !asc.alloc(static_cast<size_t>(n) * (k / 16), err)) {
          return false;
        }
        out.format = qwen4::WeightFormat::NVFP4;
        out.weight = aq.ptr;
        out.scale = static_cast<const uint8_t*>(asc.ptr);
        out.global_scale = 1.0f;
        out.row_scale = nullptr;
        plan.nvfp4_jobs.push_back(Nvfp4QuantJob{/*is_mxfp8=*/false, w->data, nullptr,
                                                static_cast<uint8_t*>(aq.ptr),
                                                static_cast<uint8_t*>(asc.ptr), &out.global_scale,
                                                n, k});
        stats.device_weight_bytes += aq.bytes + asc.bytes;
        pool.push_back(std::move(aq));
        pool.push_back(std::move(asc));
        return true;
      }
      if (allow_w8a16 && opts.quantize_w8a16 && w->shape.size() == 2 && w->shape[0] >= 64 &&
          w->shape[1] >= 256) {
        const int n = static_cast<int>(w->shape[0]);
        const int k = static_cast<int>(w->shape[1]);
        DevAlloc aq, asc;
        if (!aq.alloc(static_cast<size_t>(n) * k, err) ||
            !asc.alloc(static_cast<size_t>(n) * sizeof(float), err)) {
          return false;
        }
        plan.quant_jobs.push_back(QuantJob{w->data, static_cast<int8_t*>(aq.ptr),
                                           static_cast<float*>(asc.ptr), n, k});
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
      out.weight = stage_raw<uint16_t>(w->data, w->nbytes, /*copy_host=*/false, plan, err);
      out.scale = nullptr;
      out.global_scale = 1.0f;
      out.row_scale = nullptr;
      return out.weight != nullptr;
    }
    if (w->dtype == DType::F8_E4M3) {
      const TensorView* s = st.find(prefix + ".weight_scale");
      if (!s || s->dtype != DType::U8) {
        err = "missing MXFP8 U8 weight_scale for " + prefix;
        return false;
      }
      if (allow_nvfp4 && w->shape.size() == 2 && w->shape[0] >= 64 && w->shape[1] >= 256 &&
          (w->shape[1] % 32) == 0) {
        const int n = static_cast<int>(w->shape[0]);
        const int k = static_cast<int>(w->shape[1]);
        DevAlloc aq, asc;
        if (!aq.alloc(static_cast<size_t>(n) * (k / 2), err) ||
            !asc.alloc(static_cast<size_t>(n) * (k / 16), err)) {
          return false;
        }
        out.format = qwen4::WeightFormat::NVFP4;
        out.weight = aq.ptr;
        out.scale = static_cast<const uint8_t*>(asc.ptr);
        out.global_scale = 1.0f;
        out.row_scale = nullptr;
        plan.nvfp4_jobs.push_back(Nvfp4QuantJob{/*is_mxfp8=*/true, w->data, s->data,
                                                static_cast<uint8_t*>(aq.ptr),
                                                static_cast<uint8_t*>(asc.ptr), &out.global_scale,
                                                n, k});
        stats.device_weight_bytes += aq.bytes + asc.bytes;
        pool.push_back(std::move(aq));
        pool.push_back(std::move(asc));
        return true;
      }
      out.format = qwen4::WeightFormat::MXFP8;
      out.weight = stage_raw<uint8_t>(w->data, w->nbytes, /*copy_host=*/false, plan, err);
      if (!out.weight) return false;
      out.scale = stage_raw<uint8_t>(s->data, s->nbytes, /*copy_host=*/false, plan, err);
      out.global_scale = 1.0f;
      out.row_scale = nullptr;
      return out.scale != nullptr;
    }
    if (w->dtype == DType::U8) {
      const TensorView* s = st.find(prefix + ".weight_scale");
      const TensorView* s2 = st.find(prefix + ".weight_scale_2");
      if (!s || s->dtype != DType::F8_E4M3 || !s2 || s2->dtype != DType::F32) {
        err = "missing NVFP4 weight_scale / weight_scale_2 for " + prefix;
        return false;
      }
      out.format = qwen4::WeightFormat::NVFP4;
      out.weight = stage_raw<uint8_t>(w->data, w->nbytes, /*copy_host=*/false, plan, err);
      if (!out.weight) return false;
      out.scale = stage_raw<uint8_t>(s->data, s->nbytes, /*copy_host=*/false, plan, err);
      if (!out.scale) return false;
      std::memcpy(&out.global_scale, s2->data, sizeof(float));
      out.row_scale = nullptr;
      return true;
    }
    err = "unsupported weight dtype for " + prefix;
    return false;
  }

  bool stage_linear(const std::string& prefix, qwen4::Weight& out, bool allow_w8a16,
                    StagedUploadPlan& plan, std::string& err, bool allow_nvfp4_override = true) {
    const bool use_nvfp4 = allow_w8a16 && allow_nvfp4_override && opts.quantize_w4a16_dense;
    return stage_linear_tv(store.find(prefix + ".weight"), store, prefix, out, allow_w8a16,
                           use_nvfp4, plan, err);
  }

  bool stage_hc(const std::string& prefix, bool has_inject, HcWeights& hc, StagedUploadPlan& plan,
                std::string& err) {
    hc.norm_w = stage_bf16_tensor(store, prefix + ".hc_norm.weight", plan, err);
    if (!hc.norm_w) return false;
    if (!stage_linear(prefix + ".input_mix_weight_down", hc.down, /*allow_w8a16=*/true, plan, err))
      return false;
    if (!stage_linear(prefix + ".input_mix_weight_up", hc.up, /*allow_w8a16=*/true, plan, err))
      return false;
    hc.has_inject = has_inject;
    if (has_inject) {
      if (!stage_linear(prefix + ".block_inject_weight", hc.inject, /*allow_w8a16=*/false, plan,
                        err))
        return false;
    }
    return true;
  }

  // Parallel multi-threaded staging + async H2D upload across all 40 layers of NVFP4 experts!
  bool load_all_experts_parallel(const std::string& pre, int L, StagedUploadPlan& ptr_plan,
                                 std::string& err) {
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

    const int nthreads = std::min(std::max(1, opts.upload_threads), L);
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
          if (cudaMemcpyAsync(wbase, stage_w, pl.total_w[p], cudaMemcpyHostToDevice,
                              local_stream) != cudaSuccess ||
              cudaMemcpyAsync(sbase, stage_s, pl.total_s[p], cudaMemcpyHostToDevice,
                              local_stream) != cudaSuccess ||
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
      tbl.gate_w = stage_raw<const uint8_t*>(pl.w_ptrs[0].data(), E * sizeof(const uint8_t*), true,
                                             ptr_plan, err);
      tbl.gate_s = stage_raw<const uint8_t*>(pl.s_ptrs[0].data(), E * sizeof(const uint8_t*), true,
                                             ptr_plan, err);
      tbl.gate_gs = stage_raw<float>(pl.gs[0].data(), E * sizeof(float), true, ptr_plan, err);
      tbl.up_w = stage_raw<const uint8_t*>(pl.w_ptrs[1].data(), E * sizeof(const uint8_t*), true,
                                           ptr_plan, err);
      tbl.up_s = stage_raw<const uint8_t*>(pl.s_ptrs[1].data(), E * sizeof(const uint8_t*), true,
                                           ptr_plan, err);
      tbl.up_gs = stage_raw<float>(pl.gs[1].data(), E * sizeof(float), true, ptr_plan, err);
      tbl.down_w = stage_raw<const uint8_t*>(pl.w_ptrs[2].data(), E * sizeof(const uint8_t*), true,
                                             ptr_plan, err);
      tbl.down_s = stage_raw<const uint8_t*>(pl.s_ptrs[2].data(), E * sizeof(const uint8_t*), true,
                                             ptr_plan, err);
      tbl.down_gs = stage_raw<float>(pl.gs[2].data(), E * sizeof(float), true, ptr_plan, err);
      if (!tbl.gate_w || !tbl.down_gs) return false;
    }
    return true;
  }

  bool stage_ple(const std::string& lpre, PleWeights& ple, StagedUploadPlan& plan,
                 std::string& err) {
    const std::string ppre = lpre + ".ple";
    if (!stage_linear(ppre + ".key_proj", ple.key_proj, /*allow_w8a16=*/true, plan, err))
      return false;
    if (!stage_linear(ppre + ".value_proj", ple.value_proj, /*allow_w8a16=*/true, plan, err))
      return false;
    ple.norm_key = stage_as_f32(store, ppre + ".norm_key.weight", /*add_one=*/true, plan, err);
    ple.norm_query = stage_as_f32(store, ppre + ".norm_query.weight", /*add_one=*/true, plan, err);
    ple.norm_conv = stage_as_f32(store, ppre + ".norm_conv.weight", /*add_one=*/true, plan, err);
    ple.conv_w = stage_as_f32(store, ppre + ".conv1d.weight", /*add_one=*/false, plan, err);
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

    // Parallel pinned-staging upload of all 128 PLE shards (~11.5 GB) across 8 streams!
    // (Skip cudaHostRegister on file-backed mmap unless explicitly opted in.)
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
      sw[s] = stage_raw<uint8_t>(tw->data, tw->nbytes, /*copy_host=*/false, plan, err);
      if (!sw[s]) return false;
      ss[s] = stage_raw<uint8_t>(ts->data, ts->nbytes, /*copy_host=*/false, plan, err);
      if (!ss[s]) return false;
    }
    stats.ple_zero_copy_active = false;

    ple.table.shard_weight = stage_raw<const uint8_t*>(sw.data(), n_shards * sizeof(const uint8_t*),
                                                       true, plan, err);
    ple.table.shard_scale = stage_raw<const uint8_t*>(ss.data(), n_shards * sizeof(const uint8_t*),
                                                      true, plan, err);
    ple.table.shard_global_scale =
        stage_raw<float>(shard_gs.data(), n_shards * sizeof(float), true, plan, err);
    ple.table.multipliers = stage_raw<int64_t>(mult->data, mult->nbytes, false, plan, err);
    ple.table.offsets = stage_raw<int64_t>(offs->data, offs->nbytes, false, plan, err);
    ple.table.vocab_sizes = stage_raw<int64_t>(vszs->data, vszs->nbytes, false, plan, err);
    ple.table.head_order =
        stage_raw<int32_t>(head_order.data(), heads * sizeof(int32_t), true, plan, err);
    ple.table.heads = heads;
    ple.table.head_dim = 128;
    ple.table.max_n = max_n;
    ple.table.n_shards = n_shards;
    ple.table.rows_per_shard = rows_per_shard;
    ple.present = true;
    return ple.table.shard_weight && ple.table.head_order;
  }

  bool stage_dflash2(StagedUploadPlan& plan, std::string& err) {
    if (!df_files.open(opts.drafter_dir, err)) return false;
    if (!df_files.validate_tensors(err)) return false;
    df_cfg = df_files.cfg;

    if (df_cfg.hidden_size != static_cast<int>(cfg.hidden_size) ||
        df_cfg.vocab_size != static_cast<int>(cfg.vocab_size)) {
      err = "DFlash2 drafter hidden_size/vocab_size mismatch with target model";
      return false;
    }

    draft_block = opts.draft_block_size > 0 ? opts.draft_block_size : df_cfg.block_size;
    if (draft_block < 2 || draft_block > 16) {
      err = "draft_block must be in [2, 16]";
      return false;
    }

    if (opts.tap_mode == "hc_mix_next") {
      tap_mode = TapMode::HcMixNext;
    } else if (opts.tap_mode == "hc_mix_same") {
      tap_mode = TapMode::HcMixSame;
    } else if (opts.tap_mode == "mean_after") {
      tap_mode = TapMode::MeanAfter;
    } else {
      err = "unsupported tap_mode (expected hc_mix_next, hc_mix_same, or mean_after): " +
            opts.tap_mode;
      return false;
    }

    const int L = static_cast<int>(cfg.num_hidden_layers);
    tap_layer_slot.assign(L, -1);
    num_taps = static_cast<int>(df_cfg.target_layer_ids.size());
    for (int idx = 0; idx < num_taps; ++idx) {
      int tid = df_cfg.target_layer_ids[idx];
      int capture_l = (tap_mode == TapMode::HcMixNext) ? (tid + 1) : tid;
      if (capture_l < 0 || capture_l >= L) {
        err = "DFlash2 target_layer_id out of range for target layers";
        return false;
      }
      tap_layer_slot[capture_l] = idx;
    }

    auto df_bf16 = [&](const std::string& suffix) -> const uint16_t* {
      const TensorView* tv = df_files.find_tensor(suffix);
      if (!tv || tv->dtype != DType::BF16) {
        err = "missing BF16 DFlash2 tensor: " + suffix;
        return nullptr;
      }
      return stage_raw<uint16_t>(tv->data, tv->nbytes, false, plan, err);
    };
    auto df_lin = [&](const std::string& suffix, qwen4::Weight& out, bool allow_w8a16) -> bool {
      const TensorView* tv = df_files.find_tensor(suffix + ".weight");
      if (!tv) {
        err = "missing DFlash2 linear: " + suffix + ".weight";
        return false;
      }
      return stage_linear_tv(tv, df_files.store, suffix, out, allow_w8a16,
                             allow_w8a16 && opts.quantize_w4a16_draft, plan, err);
    };

    if (!df_lin("fc", df_fc, true)) return false;
    df_hidden_norm = df_bf16("hidden_norm.weight");
    df_norm = df_bf16("norm.weight");
    if (!df_hidden_norm || !df_norm) return false;

    if (df_cfg.selector_rank > 0) {
      if (!df_lin("candidate_selector.hidden_projection", df_sel_proj, true)) return false;
      df_pred_cb = df_bf16("candidate_selector.predecessor_codebook");
      df_succ_cb = df_bf16("candidate_selector.successor_codebook");
      if (!df_pred_cb || !df_succ_cb) return false;
    }

    const int DL = df_cfg.num_hidden_layers;
    df_layers.resize(DL);
    df_states.resize(DL);
    const size_t ring_bytes = static_cast<size_t>(df_cfg.sliding_window) *
                              df_cfg.num_key_value_heads * df_cfg.head_dim * sizeof(uint16_t);
    for (int dl = 0; dl < DL; ++dl) {
      const std::string lp = "layers." + std::to_string(dl);
      auto& lw = df_layers[dl];
      lw.input_norm = df_bf16(lp + ".input_layernorm.weight");
      lw.post_norm = df_bf16(lp + ".post_attention_layernorm.weight");
      lw.attn_conv_base = df_bf16(lp + ".attention_conv.base_kernel");
      lw.mlp_conv_base = df_bf16(lp + ".mlp_conv.base_kernel");
      lw.q_norm = df_bf16(lp + ".self_attn.q_norm.weight");
      lw.k_norm = df_bf16(lp + ".self_attn.k_norm.weight");
      if (!lw.input_norm || !lw.post_norm || !lw.attn_conv_base || !lw.mlp_conv_base ||
          !lw.q_norm || !lw.k_norm)
        return false;
      if (!df_lin(lp + ".attention_conv.kernel_projection", lw.attn_conv_proj, true)) return false;
      if (!df_lin(lp + ".mlp_conv.kernel_projection", lw.mlp_conv_proj, true)) return false;
      if (!df_lin(lp + ".self_attn.q_proj", lw.q_proj, true)) return false;
      if (!df_lin(lp + ".self_attn.k_proj", lw.k_proj, true)) return false;
      if (!df_lin(lp + ".self_attn.v_proj", lw.v_proj, true)) return false;
      if (!df_lin(lp + ".self_attn.o_proj", lw.o_proj, true)) return false;
      if (!df_lin(lp + ".mlp.gate_proj", lw.gate_proj, true)) return false;
      if (!df_lin(lp + ".mlp.up_proj", lw.up_proj, true)) return false;
      if (!df_lin(lp + ".mlp.down_proj", lw.down_proj, true)) return false;

      if (!df_states[dl].k_ring.alloc(ring_bytes, err) ||
          !df_states[dl].v_ring.alloc(ring_bytes, err))
        return false;
      stats.device_kv_bytes += 2 * ring_bytes;
    }

    // Build lossless 64K draft lm_head shortlist (or share full target lm_head when disabled)
    const int V = static_cast<int>(cfg.vocab_size);
    const int D = static_cast<int>(cfg.hidden_size);
    std::vector<uint32_t> sl_ids =
        build_draft_shortlist_ids(V, opts.draft_shortlist_size, opts.draft_shortlist_file, err);
    if (!err.empty()) return false;

    const TensorView* lm_tv = store.find("lm_head.weight");
    if (!sl_ids.empty() && lm_tv && lm_tv->dtype == DType::BF16) {
      const int SL = static_cast<int>(sl_ids.size());
      const size_t row_bytes = static_cast<size_t>(D) * sizeof(uint16_t);
      const size_t total_bf16 = static_cast<size_t>(SL) * row_bytes;
      std::vector<uint8_t> sl_bf16(total_bf16);
      const auto* src_base = static_cast<const uint8_t*>(lm_tv->data);
      for (int r = 0; r < SL; ++r) {
        std::memcpy(sl_bf16.data() + static_cast<size_t>(r) * row_bytes,
                    src_base + static_cast<size_t>(sl_ids[r]) * row_bytes, row_bytes);
      }
      const void* kept_bf16 = plan.keep_copy(sl_bf16.data(), total_bf16);
      if (opts.quantize_w4a16_draft && (D % 16) == 0) {
        DevAlloc aq, asc;
        if (!aq.alloc(static_cast<size_t>(SL) * (D / 2), err) ||
            !asc.alloc(static_cast<size_t>(SL) * (D / 16), err))
          return false;
        df_lm_head.format = qwen4::WeightFormat::NVFP4;
        df_lm_head.weight = aq.ptr;
        df_lm_head.scale = static_cast<const uint8_t*>(asc.ptr);
        df_lm_head.global_scale = 1.0f;
        df_lm_head.row_scale = nullptr;
        plan.nvfp4_jobs.push_back(Nvfp4QuantJob{/*is_mxfp8=*/false, kept_bf16, nullptr,
                                                static_cast<uint8_t*>(aq.ptr),
                                                static_cast<uint8_t*>(asc.ptr),
                                                &df_lm_head.global_scale, SL, D});
        stats.device_weight_bytes += aq.bytes + asc.bytes;
        pool.push_back(std::move(aq));
        pool.push_back(std::move(asc));
      } else if (opts.quantize_w8a16) {
        DevAlloc aq, asc;
        if (!aq.alloc(static_cast<size_t>(SL) * D, err) ||
            !asc.alloc(static_cast<size_t>(SL) * sizeof(float), err))
          return false;
        plan.quant_jobs.push_back(QuantJob{kept_bf16, static_cast<int8_t*>(aq.ptr),
                                           static_cast<float*>(asc.ptr), SL, D});
        df_lm_head.format = qwen4::WeightFormat::W8A16;
        df_lm_head.weight = aq.ptr;
        df_lm_head.row_scale = static_cast<const float*>(asc.ptr);
        stats.device_weight_bytes += aq.bytes + asc.bytes;
        pool.push_back(std::move(aq));
        pool.push_back(std::move(asc));
      } else {
        df_lm_head.format = qwen4::WeightFormat::BF16;
        df_lm_head.weight = stage_raw<uint16_t>(kept_bf16, total_bf16, false, plan, err);
        if (!df_lm_head.weight) return false;
      }
      d_df_shortlist_ids =
          stage_raw<uint32_t>(sl_ids.data(), sl_ids.size() * sizeof(uint32_t), true, plan, err);
      if (!d_df_shortlist_ids) return false;
      df_head_vocab = SL;
      stats.draft_shortlist_active = true;
    } else {
      df_lm_head = lm_head;
      d_df_shortlist_ids = nullptr;
      df_head_vocab = V;
      stats.draft_shortlist_active = false;
    }

    dflash2_ready = true;
    stats.dflash2_active = true;
    return true;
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
        cudaMallocHost(&h_tok_out, sizeof(int32_t)) != cudaSuccess ||
        cudaMallocHost(&h_spec_out, 32 * sizeof(int32_t)) != cudaSuccess) {
      err = "cudaMallocHost failed for decode scalars";
      return false;
    }
    if (!store.open(model_dir, err)) return false;
    cfg = store.config();
    if (cfg.hidden_size <= 0 || cfg.num_hidden_layers <= 0) {
      err = "invalid config.json dimensions";
      return false;
    }

    top_k = opts.override_top_k > 0
                ? opts.override_top_k
                : static_cast<int>(cfg.num_experts_per_tok > 0 ? cfg.num_experts_per_tok : 8);

    StagedUploadPlan plan;

    const std::string pre = "model.language_model.";
    embed_w = stage_bf16_tensor(store, pre + "embed_tokens.weight", plan, err);
    if (!embed_w) return false;
    if (!stage_linear("lm_head", lm_head, /*allow_w8a16=*/true, plan, err)) return false;
    if (!stage_hc(pre + "hyper_connection_mixer", /*has_inject=*/false, readout_hc, plan, err))
      return false;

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

    // 1. Stage all dense, HC, PLE (128 shards), GDN, QSA, router, and shared expert weights
    for (int i = 0; i < L; ++i) {
      std::string lpre = pre + "layers." + std::to_string(i);
      LayerWeights& lw = layers[i];
      lw.is_qsa =
          (i < static_cast<int>(cfg.layer_types.size()) && cfg.layer_types[i] == "full_attention");

      if (!stage_hc(lpre + ".attn_hyper_connection", true, lw.attn_hc, plan, err)) return false;
      if (!stage_hc(lpre + ".mlp_hyper_connection", true, lw.mlp_hc, plan, err)) return false;

      if (lw.is_qsa) {
        std::string sp = lpre + ".self_attn";
        if (!stage_linear(sp + ".q_proj", lw.qsa.q_proj, true, plan, err)) return false;
        if (!stage_linear(sp + ".k_proj", lw.qsa.k_proj, true, plan, err)) return false;
        if (!stage_linear(sp + ".v_proj", lw.qsa.v_proj, true, plan, err)) return false;
        if (!stage_linear(sp + ".o_proj", lw.qsa.o_proj, true, plan, err)) return false;
        if (!stage_linear(sp + ".indexer.index_qk_proj", lw.qsa.index_qk, true, plan, err))
          return false;
        lw.qsa.q_norm = stage_bf16_tensor(store, sp + ".q_norm.weight", plan, err);
        lw.qsa.k_norm = stage_bf16_tensor(store, sp + ".k_norm.weight", plan, err);
        lw.qsa.idx_q_norm = stage_bf16_tensor(store, sp + ".indexer.q_layernorm.weight", plan, err);
        lw.qsa.idx_k_norm = stage_bf16_tensor(store, sp + ".indexer.k_layernorm.weight", plan, err);
        if (!lw.qsa.q_norm || !lw.qsa.k_norm || !lw.qsa.idx_q_norm || !lw.qsa.idx_k_norm)
          return false;

        size_t kv_bytes =
            static_cast<size_t>(qsa_cfg.kv_heads) * opts.max_ctx * qsa_cfg.head_dim * sizeof(uint16_t);
        size_t ik_bytes = static_cast<size_t>(opts.max_ctx) * qsa_cfg.index_head_dim * sizeof(uint16_t);
        if (!qsa_states[i].k_cache.alloc(kv_bytes, err) ||
            !qsa_states[i].v_cache.alloc(kv_bytes, err) ||
            !qsa_states[i].idx_k_cache.alloc(ik_bytes, err))
          return false;
        stats.device_kv_bytes += 2 * kv_bytes + ik_bytes;
      } else {
        std::string lp = lpre + ".linear_attn";
        if (!stage_linear(lp + ".in_proj_qkv", lw.gdn.in_qkv, true, plan, err)) return false;
        if (!stage_linear(lp + ".in_proj_z", lw.gdn.in_z, true, plan, err)) return false;
        if (!stage_linear(lp + ".in_proj_a", lw.gdn.in_a, false, plan, err)) return false;
        if (!stage_linear(lp + ".in_proj_b", lw.gdn.in_b, false, plan, err)) return false;
        if (!stage_linear(lp + ".out_proj", lw.gdn.out_proj, true, plan, err)) return false;
        const TensorView* cw = store.find(lp + ".conv1d.weight");
        const TensorView* nw = store.find(lp + ".norm.weight");
        if (!cw || !nw) {
          err = "missing GDN conv/norm at layer " + std::to_string(i);
          return false;
        }
        lw.gdn.conv_w = stage_raw<uint8_t>(cw->data, cw->nbytes, false, plan, err);
        lw.gdn.norm_w = stage_raw<uint8_t>(nw->data, nw->nbytes, false, plan, err);
        lw.gdn.a_log = stage_as_f32(store, lp + ".A_log", false, plan, err);
        lw.gdn.dt_bias = stage_as_f32(store, lp + ".dt_bias", false, plan, err);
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
        if (!stage_ple(lpre, lw.ple, plan, err)) return false;
        ple_layer = i;
        int taps = static_cast<int>(cfg.ple_conv_kernel_size > 0 ? cfg.ple_conv_kernel_size : 4);
        int dil = static_cast<int>(cfg.ngram_size > 0 ? cfg.ngram_size : 3);
        size_t pt_bytes =
            static_cast<size_t>((taps - 1) * dil) * cfg.hc_count * cfg.hidden_size * sizeof(uint16_t);
        if (!ple_state.conv_tail.alloc(pt_bytes, err)) return false;
        stats.device_kv_bytes += pt_bytes;
      }

      if (!stage_linear(lpre + ".mlp.gate", lw.router, /*allow_w8a16=*/true, plan, err,
                        /*allow_nvfp4_override=*/false))
        return false;
      if (!stage_linear(lpre + ".mlp.shared_expert.gate_proj", lw.shared_gate, true, plan, err))
        return false;
      if (!stage_linear(lpre + ".mlp.shared_expert.up_proj", lw.shared_up, true, plan, err))
        return false;
      if (!stage_linear(lpre + ".mlp.shared_expert.down_proj", lw.shared_down, true, plan, err))
        return false;
      if (!stage_linear(lpre + ".mlp.shared_expert_gate", lw.shared_expert_gate, false, plan, err))
        return false;
    }

    // Optional M3 DFlash2 drafter staging (uploads in the same parallel pass!)
    if (!opts.drafter_dir.empty()) {
      if (!stage_dflash2(plan, err)) return false;
    }

    // 2. Execute ALL raw H2D uploads (incl. 11.5 GB PLE shards!) + W8A16 + NVFP4 quantizations in parallel!
    {
      ParallelUploader uploader;
      if (!uploader.init(opts.upload_threads, 16ull * 1024ull * 1024ull, err)) return false;
      if (!uploader.upload_batch(plan.raw_jobs, err)) return false;
      if (!uploader.upload_and_quantize_w8a16_batch(plan.quant_jobs, err)) return false;
      if (!uploader.upload_and_quantize_nvfp4_batch(plan.nvfp4_jobs, err)) return false;
      plan.raw_jobs.clear();
      plan.quant_jobs.clear();
      plan.nvfp4_jobs.clear();
      plan.host_keep.clear();

      // 3. Parallel multi-threaded upload of all 40 layers of NVFP4 experts
      if (!load_all_experts_parallel(pre, L, plan, err)) return false;
      if (!uploader.upload_batch(plan.raw_jobs, err)) return false;
      uploader.shutdown();
    }

    // 4. Allocate reusable activation & workspace buffers
    const int B = dflash2_ready ? draft_block : 1;
    const int R = std::max(opts.max_batch_rows, B);
    const int D = static_cast<int>(cfg.hidden_size);
    const int S = static_cast<int>(cfg.hc_count);
    const int W = D * S;
    const int LR = static_cast<int>(cfg.hc_lowrank);
    const int E = static_cast<int>(cfg.num_experts);
    const int MI = static_cast<int>(cfg.moe_intermediate_size);
    const int SI = static_cast<int>(cfg.shared_expert_intermediate_size);

    if (!d_pos.alloc(sizeof(int32_t), err) || !d_rope_delta.alloc(sizeof(int32_t), err) ||
        !d_ple_hist2.alloc(2 * sizeof(int32_t), err) ||
        !d_mrope_pos.alloc(static_cast<size_t>(R) * 3 * sizeof(int32_t), err) ||
        !d_vis_slot_idx.alloc(static_cast<size_t>(R) * sizeof(int32_t), err) ||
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
        !d_qkv.alloc(static_cast<size_t>(R) * std::max(C_gdn, 2 * qsa_cfg.heads * qsa_cfg.head_dim) * 2,
                     err) ||
        !d_z.alloc(static_cast<size_t>(R) * std::max(NV * 128, qsa_cfg.heads * qsa_cfg.head_dim) * 2,
                   err) ||
        !d_a.alloc(static_cast<size_t>(R) * NV * 2, err) ||
        !d_b.alloc(static_cast<size_t>(R) * NV * 2, err) ||
        !d_k_new.alloc(static_cast<size_t>(R) * qsa_cfg.kv_heads * qsa_cfg.head_dim * 2, err) ||
        !d_v_new.alloc(static_cast<size_t>(R) * qsa_cfg.kv_heads * qsa_cfg.head_dim * 2, err) ||
        !d_idx_qk.alloc(static_cast<size_t>(R) * (qsa_cfg.index_heads + 1) * qsa_cfg.index_head_dim * 2,
                        err) ||
        !d_router_log.alloc(static_cast<size_t>(R) * E * 2, err) ||
        !d_picks.alloc(static_cast<size_t>(R) * top_k * sizeof(int32_t), err) ||
        !d_weights.alloc(static_cast<size_t>(R) * top_k * 2, err) ||
        !d_logits.alloc(static_cast<size_t>(B) * cfg.vocab_size * 2, err) ||
        !d_argmax_id.alloc(static_cast<size_t>(B) * sizeof(int32_t), err) ||
        !d_qsa_ws.alloc(qwen4::qsa_workspace_bytes(R, opts.max_ctx, qsa_cfg), err) ||
        !d_ple_ws.alloc(qwen4::ple_step_workspace_bytes(R, S, D, 2048), err) ||
        !d_moe_ws.alloc(qwen4::moe_workspace_bytes(R, D, MI, SI, top_k), err) ||
        !d_gdn_prefill_ws.alloc(qwen4::gdn_prefill_workspace_bytes(R, NK, NV), err)) {
      return false;
    }

    // 5. Allocate speculative + DFlash2 scratch buffers
    if (dflash2_ready) {
      const int slots = B - 1;
      const int df_qh = df_cfg.num_attention_heads;
      const int df_kvh = df_cfg.num_key_value_heads;
      const int df_hd = df_cfg.head_dim;
      const int df_groups = df_cfg.hidden_size / df_cfg.conv_group_size;
      const int df_inter = df_cfg.intermediate_size;
      const int df_topk = df_cfg.selector_top_k;
      const int df_rank = std::max(1, df_cfg.selector_rank);

      for (int i = 0; i < L; ++i) {
        if (!layers[i].is_qsa) {
          if (!gdn_states[i].v_qkv.alloc(static_cast<size_t>(B) * C_gdn * 2, err) ||
              !gdn_states[i].v_a.alloc(static_cast<size_t>(B) * NV * 2, err) ||
              !gdn_states[i].v_b.alloc(static_cast<size_t>(B) * NV * 2, err))
            return false;
        }
      }

      if (!d_anchor.alloc(sizeof(int32_t), err) || !d_next_anchor.alloc(sizeof(int32_t), err) ||
          !d_spec_out.alloc(static_cast<size_t>(1 + B) * sizeof(int32_t), err) ||
          !d_ple_emb.alloc(static_cast<size_t>(B) * 2048 * 2, err) ||
          !d_ple_keys.alloc(static_cast<size_t>(B) * W * 2, err) ||
          !d_ple_vals.alloc(static_cast<size_t>(B) * D * 2, err) ||
          !d_ple_norm_gated.alloc(static_cast<size_t>(B) * W * 2, err) ||
          !d_taps.alloc(static_cast<size_t>(R) * num_taps * D * 2, err) ||
          !d_df_ctx_fc.alloc(static_cast<size_t>(R) * D * 2, err) ||
          !d_df_ctx_h.alloc(static_cast<size_t>(R) * D * 2, err) ||
          !d_df_ctx_k.alloc(static_cast<size_t>(R) * df_kvh * df_hd * 2, err) ||
          !d_df_ctx_v.alloc(static_cast<size_t>(R) * df_kvh * df_hd * 2, err) ||
          !d_df_in_ids.alloc(static_cast<size_t>(B) * sizeof(int32_t), err) ||
          !d_df_h.alloc(static_cast<size_t>(B) * D * 2, err) ||
          !d_df_norm.alloc(static_cast<size_t>(B) * D * 2, err) ||
          !d_df_dyn.alloc(static_cast<size_t>(B) * 4 * df_groups * 2, err) ||
          !d_df_conv_in.alloc(static_cast<size_t>(B) * D * 2, err) ||
          !d_df_q_raw.alloc(static_cast<size_t>(B) * df_qh * df_hd * 2, err) ||
          !d_df_k_raw.alloc(static_cast<size_t>(B) * df_kvh * df_hd * 2, err) ||
          !d_df_v_raw.alloc(static_cast<size_t>(B) * df_kvh * df_hd * 2, err) ||
          !d_df_q.alloc(static_cast<size_t>(B) * df_qh * df_hd * 2, err) ||
          !d_df_k_blk.alloc(static_cast<size_t>(B) * df_kvh * df_hd * 2, err) ||
          !d_df_v_blk.alloc(static_cast<size_t>(B) * df_kvh * df_hd * 2, err) ||
          !d_df_attn_out.alloc(static_cast<size_t>(B) * df_qh * df_hd * 2, err) ||
          !d_df_attn_part.alloc(
              dflash2::sliding_gqa_partial_bytes(B, df_qh, df_kvh, df_hd, df_cfg.sliding_window),
              err) ||
          !d_df_o_out.alloc(static_cast<size_t>(B) * D * 2, err) ||
          !d_df_gate.alloc(static_cast<size_t>(B) * df_inter * 2, err) ||
          !d_df_up.alloc(static_cast<size_t>(B) * df_inter * 2, err) ||
          !d_df_act.alloc(static_cast<size_t>(B) * df_inter * 2, err) ||
          !d_df_final.alloc(static_cast<size_t>(slots) * D * 2, err) ||
          !d_df_logits.alloc(static_cast<size_t>(slots) * df_head_vocab * 2, err) ||
          !d_df_uvals.alloc(static_cast<size_t>(slots) * df_topk * sizeof(float), err) ||
          !d_df_uids.alloc(static_cast<size_t>(slots) * df_topk * sizeof(uint32_t), err) ||
          !d_df_hsel.alloc(static_cast<size_t>(slots) * df_rank * 2, err)) {
        return false;
      }
    }

    // 5b. Load native Qwen4 ViT vision encoder if model.visual.* weights are present
    if (!vision.load(store, err)) return false;
    stats.vision_active = vision.is_loaded();
    stats.device_weight_bytes += vision.device_bytes();

    reset();
    cudaDeviceSynchronize();
    stats.load_ms = elapsed_ms(t0);

    // 6. Pre-capture static CUDA Graphs (W=1 decode + full DFlash2 speculative round!)
    if (opts.use_cuda_graph) {
      auto tg0 = Clock::now();
      if (!capture_decode_graph(err)) {
        std::fprintf(stderr, "blackfold: W=1 CUDA Graph capture fallback (%s)\n", err.c_str());
        err.clear();
        stats.cuda_graph_active = false;
      } else {
        stats.cuda_graph_active = true;
      }
      reset();

      if (dflash2_ready) {
        if (!capture_spec_graph(draft_block, spec_graph, spec_graph_exec, err)) {
          std::fprintf(stderr, "blackfold: DFlash2 spec CUDA Graph capture fallback (%s)\n",
                       err.c_str());
          err.clear();
          stats.spec_graph_active = false;
        } else {
          stats.spec_graph_active = true;
        }
        reset();
        if (stats.spec_graph_active && opts.adaptive_w && draft_block > 4) {
          if (!capture_spec_graph(4, spec_graph_w4, spec_graph_exec_w4, err)) {
            std::fprintf(stderr, "blackfold: DFlash2 W=4 graph fallback (%s)\n", err.c_str());
            err.clear();
          }
          reset();
        }
      }
      stats.graph_capture_ms = elapsed_ms(tg0);
    }

    return true;
  }

  void sync_dev_state_from_host() {
    int32_t p32 = static_cast<int32_t>(pos);
    cudaMemcpyAsync(d_pos.ptr, &p32, sizeof(int32_t), cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(d_rope_delta.ptr, &rope_delta, sizeof(int32_t), cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(d_ple_hist2.ptr, ple_state.hist, 2 * sizeof(int32_t), cudaMemcpyHostToDevice,
                    stream);
  }

  void reset() {
    pos = 0;
    rope_delta = 0;
    stats.spec_rounds = 0;
    stats.spec_accepted_tokens = 0;
    stats.spec_avg_accept = 0.0;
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
                                  static_cast<uint16_t*>(d_hc_down.ptr), nullptr, rows, LR, W,
                                  stream),
               "hc_down"))
      return false;
    if (!check(qwen4::launch_hc_act(static_cast<const uint16_t*>(d_hc_down.ptr),
                                    static_cast<uint16_t*>(d_hc_low.ptr),
                                    static_cast<long long>(rows) * LR, S, 0, stream),
               "hc_act_low"))
      return false;
    if (!check(qwen4::launch_gemv(hc.up, static_cast<const uint16_t*>(d_hc_low.ptr),
                                  static_cast<uint16_t*>(d_hc_up.ptr), nullptr, rows, W, LR,
                                  stream),
               "hc_up"))
      return false;
    if (!check(qwen4::launch_hc_mix_gated(static_cast<const uint16_t*>(d_normed.ptr),
                                          static_cast<const uint16_t*>(d_hc_up.ptr),
                                          static_cast<uint16_t*>(d_mixed.ptr), rows, D, S, stream),
               "hc_mix_gated"))
      return false;
    if (hc.has_inject) {
      if (hc.inject.format == qwen4::WeightFormat::BF16) {
        if (!check(qwen4::launch_hc_fused_inject_act(
                       static_cast<const uint16_t*>(d_normed.ptr),
                       static_cast<const uint16_t*>(hc.inject.weight),
                       static_cast<uint16_t*>(d_hc_inj.ptr), rows, W, S, stream),
                   "hc_fused_inject_act"))
          return false;
      } else {
        if (!check(qwen4::launch_gemv(hc.inject, static_cast<const uint16_t*>(d_normed.ptr),
                                      static_cast<uint16_t*>(d_hc_inj_raw.ptr), nullptr, rows, S, W,
                                      stream),
                   "hc_inject"))
          return false;
        if (!check(qwen4::launch_hc_act(static_cast<const uint16_t*>(d_hc_inj_raw.ptr),
                                        static_cast<uint16_t*>(d_hc_inj.ptr),
                                        static_cast<long long>(rows) * S, S, 1, stream),
                   "hc_act_inj"))
          return false;
      }
    }
    return true;
  }

  // Append `rows` target taps (in d_taps) into all 5 DFlash2 context KV rings.
  // If d_pos0 != nullptr, uses device position + optional device row count d_rows (CUDA Graph safe).
  bool enqueue_dflash2_ctx_append(const int32_t* d_pos0, int pos0_host, const int32_t* d_rows,
                                  int rows, std::string& err) {
    const int D = df_cfg.hidden_size;
    const int kvh = df_cfg.num_key_value_heads;
    const int hd = df_cfg.head_dim;
    const int kv_dim = kvh * hd;
    const int ring = df_cfg.sliding_window;
    const float eps = df_cfg.rms_norm_eps;
    const float theta = df_cfg.rope_theta;

    auto check = [&](int rc, const char* what) -> bool {
      if (rc == 0) return true;
      err = std::string(what) + " failed (cuda rc=" + std::to_string(rc) + ")";
      return false;
    };

    if (!check(qwen4::launch_gemv(df_fc, static_cast<const uint16_t*>(d_taps.ptr),
                                  static_cast<uint16_t*>(d_df_ctx_fc.ptr), nullptr, rows, D,
                                  num_taps * D, stream),
               "df_fc"))
      return false;
    if (!check(dflash2::launch_rmsnorm(static_cast<const uint16_t*>(d_df_ctx_fc.ptr),
                                       df_hidden_norm, static_cast<uint16_t*>(d_df_ctx_h.ptr), rows,
                                       D, eps, stream),
               "df_hidden_norm"))
      return false;

    for (int dl = 0; dl < df_cfg.num_hidden_layers; ++dl) {
      const auto& lw = df_layers[dl];
      auto& st = df_states[dl];
      if (!check(qwen4::launch_gemv(lw.k_proj, static_cast<const uint16_t*>(d_df_ctx_h.ptr),
                                    static_cast<uint16_t*>(d_df_ctx_k.ptr), nullptr, rows, kv_dim,
                                    D, stream),
                 "df_ctx_k"))
        return false;
      if (!check(qwen4::launch_gemv(lw.v_proj, static_cast<const uint16_t*>(d_df_ctx_h.ptr),
                                    static_cast<uint16_t*>(d_df_ctx_v.ptr), nullptr, rows, kv_dim,
                                    D, stream),
                 "df_ctx_v"))
        return false;
      if (!check(dflash2::launch_ctx_kv_append(
                     static_cast<const uint16_t*>(d_df_ctx_k.ptr),
                     static_cast<const uint16_t*>(d_df_ctx_v.ptr), lw.k_norm,
                     static_cast<uint16_t*>(st.k_ring.ptr), static_cast<uint16_t*>(st.v_ring.ptr),
                     d_pos0, pos0_host, d_rows, rows, kvh, hd, ring, eps, theta, stream),
                 "df_ctx_kv_append"))
        return false;
    }
    return true;
  }

  // Enqueues the full 40-layer forward pass for `rows` (prefill or W=1 decode).
  bool enqueue_forward(int rows, bool devpos_decode, bool compute_next, bool capture_taps,
                       std::string& err, bool has_vis_chunk = false, bool has_mrope_chunk = false) {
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
                                               static_cast<int32_t*>(d_ngram_toks.ptr), eos,
                                               stream),
                 "ple_decode_prep"))
        return false;
    }

    if (!check(qwen4::launch_embed_lookup(static_cast<const int32_t*>(d_tokens.ptr), embed_w,
                                          static_cast<uint16_t*>(d_h.ptr), rows, D, S, V, stream),
               "embed"))
      return false;
    if (has_vis_chunk) {
      if (!check(qwen4::launch_inject_vision_embeds(
                     static_cast<const int32_t*>(d_vis_slot_idx.ptr),
                     static_cast<const uint16_t*>(d_vis_embeds.ptr),
                     static_cast<uint16_t*>(d_h.ptr), rows, D, S, stream),
                 "inject_vision_embeds"))
        return false;
    }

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

      if (capture_taps && tap_mode != TapMode::MeanAfter && tap_layer_slot[i] >= 0) {
        if (!check(qwen4::launch_tap_copy_slot(static_cast<const uint16_t*>(d_mixed.ptr),
                                               static_cast<uint16_t*>(d_taps.ptr), rows, D,
                                               num_taps, tap_layer_slot[i], stream),
                   "tap_copy"))
          return false;
      }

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
                                      (qsa_cfg.index_heads + 1) * qsa_cfg.index_head_dim, D,
                                      stream),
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
                         static_cast<const int32_t*>(d_pos.ptr), opts.max_ctx, qsa_cfg, stream,
                         static_cast<const int32_t*>(d_rope_delta.ptr)),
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
                         opts.max_ctx, qsa_cfg, stream,
                         has_mrope_chunk ? static_cast<const int32_t*>(d_mrope_pos.ptr) : nullptr,
                         static_cast<const int32_t*>(d_rope_delta.ptr)),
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
                                      static_cast<uint16_t*>(d_qkv.ptr), nullptr, rows, C_gdn, D,
                                      stream),
                   "gdn_qkv"))
          return false;
        if (!check(qwen4::launch_gemv(g.in_z, static_cast<const uint16_t*>(d_mixed.ptr),
                                      static_cast<uint16_t*>(d_z.ptr), nullptr, rows, NV * 128, D,
                                      stream),
                   "gdn_z"))
          return false;
        if (!check(qwen4::launch_gemv(g.in_a, static_cast<const uint16_t*>(d_mixed.ptr),
                                      static_cast<uint16_t*>(d_a.ptr), nullptr, rows, NV, D,
                                      stream),
                   "gdn_a"))
          return false;
        if (!check(qwen4::launch_gemv(g.in_b, static_cast<const uint16_t*>(d_mixed.ptr),
                                      static_cast<uint16_t*>(d_b.ptr), nullptr, rows, NV, D,
                                      stream),
                   "gdn_b"))
          return false;
        if (!devpos_decode && rows >= 32) {
          if (!check(qwen4::launch_gdn_prefill(
                         static_cast<const uint16_t*>(d_qkv.ptr),
                         static_cast<const uint16_t*>(d_z.ptr),
                         static_cast<const uint16_t*>(d_b.ptr),
                         static_cast<const uint16_t*>(d_a.ptr),
                         static_cast<uint16_t*>(gs.conv_tail.ptr), g.conv_w, g.a_log, g.dt_bias,
                         g.norm_w, eps, static_cast<float*>(gs.state.ptr),
                         static_cast<uint16_t*>(d_z.ptr), d_gdn_prefill_ws.ptr, rows, NK, NV,
                         /*gate_sigmoid=*/1, g.flags, stream),
                     "gdn_prefill"))
            return false;
        } else {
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
        }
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
                                    static_cast<uint16_t*>(d_router_log.ptr), nullptr, rows, E, D,
                                    stream),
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

      if (capture_taps && tap_mode == TapMode::MeanAfter && tap_layer_slot[i] >= 0) {
        if (!check(qwen4::launch_tap_mean_streams_slot(
                       static_cast<const uint16_t*>(d_h.ptr), static_cast<uint16_t*>(d_taps.ptr),
                       rows, D, S, num_taps, tap_layer_slot[i], stream),
                   "tap_mean"))
          return false;
      }
    }

    if (devpos_decode) {
      if (!check(qwen4::launch_advance_pos(static_cast<int32_t*>(d_pos.ptr), 1, stream),
                 "advance_pos"))
        return false;
    }

    if (!compute_next) return true;

    if (rows > 1) {
      const uint16_t* last_h =
          static_cast<const uint16_t*>(d_h.ptr) + static_cast<size_t>(rows - 1) * S * D;
      cudaMemcpyAsync(d_h.ptr, last_h, static_cast<size_t>(S) * D * 2, cudaMemcpyDeviceToDevice,
                      stream);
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

  // Enqueues ONE complete DFlash2 speculative round (100% device-driven, CUDA Graph capturable!):
  //   1. DFlash2 5-layer draft + 64K shortlist topk + bigram selector walk -> d_tokens[0..B-1]
  //   2. Target 40-layer read-only verify (W=B, unique-expert grouped MoE) -> d_argmax_id[0..B-1]
  //   3. Greedy exact accept -> d_spec_out[0]=accepted (1..B), d_spec_out[1..accepted]=tokens
  //   4. Zero-snapshot GDN + PLE commit (accepted rows) + DFlash2 context KV append + d_pos += accepted
  bool enqueue_spec_round(int B, std::string& err, cudaEvent_t* ev = nullptr,
                          bool detail_prof = false) {
    const int slots = B - 1;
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

    const int df_qh = df_cfg.num_attention_heads;
    const int df_kvh = df_cfg.num_key_value_heads;
    const int df_hd = df_cfg.head_dim;
    const int df_qdim = df_qh * df_hd;
    const int df_kvdim = df_kvh * df_hd;
    const int df_groups = df_cfg.hidden_size / df_cfg.conv_group_size;
    const int df_inter = df_cfg.intermediate_size;
    const int df_ring = df_cfg.sliding_window;
    const float df_eps = df_cfg.rms_norm_eps;
    const float df_theta = df_cfg.rope_theta;

    auto check = [&](int rc, const char* what) -> bool {
      if (rc == 0) return true;
      err = std::string(what) + " failed (cuda rc=" + std::to_string(rc) + ")";
      return false;
    };

    // --- 1. DFlash2 Draft (block_size = B) ---
    if (!check(dflash2::launch_prepare_draft_ids(static_cast<const int32_t*>(d_anchor.ptr),
                                                 static_cast<int32_t*>(d_df_in_ids.ptr), B,
                                                 df_cfg.mask_token_id, stream),
               "df_prep_ids"))
      return false;
    if (!check(qwen4::launch_embed_lookup(static_cast<const int32_t*>(d_df_in_ids.ptr), embed_w,
                                          static_cast<uint16_t*>(d_df_h.ptr), B, D, /*streams=*/1,
                                          V, stream),
               "df_embed"))
      return false;

    for (int dl = 0; dl < df_cfg.num_hidden_layers; ++dl) {
      const auto& lw = df_layers[dl];
      const auto& st = df_states[dl];
      // Attention stage
      if (!check(dflash2::launch_rmsnorm(static_cast<const uint16_t*>(d_df_h.ptr), lw.input_norm,
                                         static_cast<uint16_t*>(d_df_norm.ptr), B, D, df_eps,
                                         stream),
                 "df_in_norm"))
        return false;
      if (!check(qwen4::launch_gemv(lw.attn_conv_proj, static_cast<const uint16_t*>(d_df_norm.ptr),
                                    static_cast<uint16_t*>(d_df_dyn.ptr), nullptr, B,
                                    4 * df_groups, D, stream),
                 "df_attn_conv_proj"))
        return false;
      if (!check(dflash2::launch_grouped_conv(static_cast<const uint16_t*>(d_df_norm.ptr),
                                              static_cast<const uint16_t*>(d_df_dyn.ptr),
                                              lw.attn_conv_base, nullptr,
                                              static_cast<uint16_t*>(d_df_conv_in.ptr), B, D, B,
                                              df_groups, /*side=*/0, stream),
                 "df_attn_conv0"))
        return false;
      if (!check(qwen4::launch_gemv(lw.q_proj, static_cast<const uint16_t*>(d_df_conv_in.ptr),
                                    static_cast<uint16_t*>(d_df_q_raw.ptr), nullptr, B, df_qdim, D,
                                    stream),
                 "df_q"))
        return false;
      if (!check(qwen4::launch_gemv(lw.k_proj, static_cast<const uint16_t*>(d_df_conv_in.ptr),
                                    static_cast<uint16_t*>(d_df_k_raw.ptr), nullptr, B, df_kvdim, D,
                                    stream),
                 "df_k"))
        return false;
      if (!check(qwen4::launch_gemv(lw.v_proj, static_cast<const uint16_t*>(d_df_conv_in.ptr),
                                    static_cast<uint16_t*>(d_df_v_raw.ptr), nullptr, B, df_kvdim, D,
                                    stream),
                 "df_v"))
        return false;
      if (!check(dflash2::launch_block_qkv_prep(
                     static_cast<const uint16_t*>(d_df_q_raw.ptr),
                     static_cast<const uint16_t*>(d_df_k_raw.ptr),
                     static_cast<const uint16_t*>(d_df_v_raw.ptr), lw.q_norm, lw.k_norm,
                     static_cast<uint16_t*>(d_df_q.ptr), static_cast<uint16_t*>(d_df_k_blk.ptr),
                     static_cast<uint16_t*>(d_df_v_blk.ptr), static_cast<const int32_t*>(d_pos.ptr),
                     B, df_qh, df_kvh, df_hd, df_eps, df_theta, stream),
                 "df_block_qkv"))
        return false;
      if (!check(dflash2::launch_sliding_gqa(
                     static_cast<const uint16_t*>(d_df_q.ptr),
                     static_cast<const uint16_t*>(d_df_k_blk.ptr),
                     static_cast<const uint16_t*>(d_df_v_blk.ptr),
                     static_cast<const uint16_t*>(st.k_ring.ptr),
                     static_cast<const uint16_t*>(st.v_ring.ptr),
                     static_cast<uint16_t*>(d_df_attn_out.ptr),
                     static_cast<float*>(d_df_attn_part.ptr),
                     static_cast<const int32_t*>(d_pos.ptr), B, df_qh, df_kvh, df_hd,
                     df_cfg.sliding_window, df_ring, df_cfg.is_causal ? 1 : 0, stream),
                 "df_sliding_gqa"))
        return false;
      if (!check(qwen4::launch_gemv(lw.o_proj, static_cast<const uint16_t*>(d_df_attn_out.ptr),
                                    static_cast<uint16_t*>(d_df_o_out.ptr), nullptr, B, D, df_qdim,
                                    stream),
                 "df_o"))
        return false;
      if (!check(dflash2::launch_grouped_conv(static_cast<const uint16_t*>(d_df_o_out.ptr),
                                              static_cast<const uint16_t*>(d_df_dyn.ptr),
                                              lw.attn_conv_base,
                                              static_cast<const uint16_t*>(d_df_h.ptr),
                                              static_cast<uint16_t*>(d_df_h.ptr), B, D, B,
                                              df_groups, /*side=*/1, stream),
                 "df_attn_conv1"))
        return false;

      // MLP stage
      if (!check(dflash2::launch_rmsnorm(static_cast<const uint16_t*>(d_df_h.ptr), lw.post_norm,
                                         static_cast<uint16_t*>(d_df_norm.ptr), B, D, df_eps,
                                         stream),
                 "df_post_norm"))
        return false;
      if (!check(qwen4::launch_gemv(lw.mlp_conv_proj, static_cast<const uint16_t*>(d_df_norm.ptr),
                                    static_cast<uint16_t*>(d_df_dyn.ptr), nullptr, B,
                                    4 * df_groups, D, stream),
                 "df_mlp_conv_proj"))
        return false;
      if (!check(dflash2::launch_grouped_conv(static_cast<const uint16_t*>(d_df_norm.ptr),
                                              static_cast<const uint16_t*>(d_df_dyn.ptr),
                                              lw.mlp_conv_base, nullptr,
                                              static_cast<uint16_t*>(d_df_conv_in.ptr), B, D, B,
                                              df_groups, /*side=*/0, stream),
                 "df_mlp_conv0"))
        return false;
      if (!check(qwen4::launch_gemv(lw.gate_proj, static_cast<const uint16_t*>(d_df_conv_in.ptr),
                                    static_cast<uint16_t*>(d_df_gate.ptr), nullptr, B, df_inter, D,
                                    stream),
                 "df_gate"))
        return false;
      if (!check(qwen4::launch_gemv(lw.up_proj, static_cast<const uint16_t*>(d_df_conv_in.ptr),
                                    static_cast<uint16_t*>(d_df_up.ptr), nullptr, B, df_inter, D,
                                    stream),
                 "df_up"))
        return false;
      if (!check(dflash2::launch_silu_mul(static_cast<const uint16_t*>(d_df_gate.ptr),
                                          static_cast<const uint16_t*>(d_df_up.ptr),
                                          static_cast<uint16_t*>(d_df_act.ptr), B * df_inter,
                                          stream),
                 "df_silu_mul"))
        return false;
      if (!check(qwen4::launch_gemv(lw.down_proj, static_cast<const uint16_t*>(d_df_act.ptr),
                                    static_cast<uint16_t*>(d_df_o_out.ptr), nullptr, B, D, df_inter,
                                    stream),
                 "df_down"))
        return false;
      if (!check(dflash2::launch_grouped_conv(static_cast<const uint16_t*>(d_df_o_out.ptr),
                                              static_cast<const uint16_t*>(d_df_dyn.ptr),
                                              lw.mlp_conv_base,
                                              static_cast<const uint16_t*>(d_df_h.ptr),
                                              static_cast<uint16_t*>(d_df_h.ptr), B, D, B,
                                              df_groups, /*side=*/1, stream),
                 "df_mlp_conv1"))
        return false;
    }

    // Mask rows [1 .. B-1] -> final norm -> draft head (64K shortlist or full) -> topk16 -> walk
    const uint16_t* mask_rows = static_cast<const uint16_t*>(d_df_h.ptr) + static_cast<size_t>(D);
    if (!check(dflash2::launch_rmsnorm(mask_rows, df_norm, static_cast<uint16_t*>(d_df_final.ptr),
                                       slots, D, df_eps, stream),
               "df_final_norm"))
      return false;
    if (!check(qwen4::launch_gemv(df_lm_head, static_cast<const uint16_t*>(d_df_final.ptr),
                                  static_cast<uint16_t*>(d_df_logits.ptr), nullptr, slots,
                                  df_head_vocab, D, stream),
               "df_lm_head"))
      return false;
    if (!check(dflash2::launch_topk16_bf16(static_cast<const uint16_t*>(d_df_logits.ptr),
                                           d_df_shortlist_ids, static_cast<float*>(d_df_uvals.ptr),
                                           static_cast<uint32_t*>(d_df_uids.ptr), slots,
                                           df_head_vocab, df_cfg.selector_top_k, stream),
               "df_topk16"))
      return false;
    if (df_pred_cb != nullptr && df_succ_cb != nullptr && df_cfg.selector_rank > 0) {
      if (!check(qwen4::launch_gemv(df_sel_proj, static_cast<const uint16_t*>(d_df_final.ptr),
                                    static_cast<uint16_t*>(d_df_hsel.ptr), nullptr, slots,
                                    df_cfg.selector_rank, D, stream),
                 "df_sel_proj"))
        return false;
    }
    if (!check(dflash2::launch_selector_walk(
                   static_cast<const float*>(d_df_uvals.ptr),
                   static_cast<const uint32_t*>(d_df_uids.ptr),
                   static_cast<const uint16_t*>(d_df_hsel.ptr), df_pred_cb, df_succ_cb,
                   static_cast<const int32_t*>(d_anchor.ptr), static_cast<int32_t*>(d_tokens.ptr),
                   slots, df_cfg.selector_rank, df_cfg.selector_top_k, V,
                   df_cfg.final_logit_softcapping, stream),
               "df_selector_walk"))
      return false;

    // --- 2. Target 40-Layer Read-Only Verify (rows = B, bit-exact to W=1!) ---
    if (ev) cudaEventRecord(ev[1], stream);
    if (ple_layer >= 0) {
      if (!check(qwen4::launch_ple_verify_prep(static_cast<const int32_t*>(d_tokens.ptr),
                                               static_cast<const int32_t*>(d_ple_hist2.ptr),
                                               static_cast<int32_t*>(d_ngram_toks.ptr), B, eos,
                                               stream),
                 "ple_verify_prep"))
        return false;
    }
    if (!check(qwen4::launch_embed_lookup(static_cast<const int32_t*>(d_tokens.ptr), embed_w,
                                          static_cast<uint16_t*>(d_h.ptr), B, D, S, V, stream),
               "verify_embed"))
      return false;

    double t_ple = 0, t_hc = 0, t_qsa_proj = 0, t_qsa_kern = 0, t_gdn_proj = 0, t_gdn_kern = 0,
           t_router = 0, t_moe_fwd = 0, t_wb = 0;
    auto mark = [&](double& acc_ms, auto&& fn) -> bool {
      if (!detail_prof) return fn();
      cudaEvent_t a, b;
      cudaEventCreate(&a);
      cudaEventCreate(&b);
      cudaEventRecord(a, stream);
      bool ok = fn();
      cudaEventRecord(b, stream);
      cudaEventSynchronize(b);
      float dt = 0.0f;
      cudaEventElapsedTime(&dt, a, b);
      acc_ms += dt;
      cudaEventDestroy(a);
      cudaEventDestroy(b);
      return ok;
    };

    for (int i = 0; i < L; ++i) {
      const LayerWeights& lw = layers[i];
      if (lw.ple.present) {
        if (!mark(t_ple, [&]() {
          int taps = static_cast<int>(cfg.ple_conv_kernel_size > 0 ? cfg.ple_conv_kernel_size : 4);
          int dil = static_cast<int>(cfg.ngram_size > 0 ? cfg.ngram_size : 3);
          if (!check(qwen4::launch_ple_gather(static_cast<const int32_t*>(d_ngram_toks.ptr),
                                              lw.ple.table, static_cast<uint16_t*>(d_ple_emb.ptr), B,
                                              stream),
                     "ple_v_gather"))
            return false;
          if (!check(qwen4::launch_gemv(lw.ple.key_proj, static_cast<const uint16_t*>(d_ple_emb.ptr),
                                        static_cast<uint16_t*>(d_ple_keys.ptr), nullptr, B, S * D,
                                        2048, stream),
                     "ple_v_key"))
            return false;
          if (!check(qwen4::launch_gemv(lw.ple.value_proj,
                                        static_cast<const uint16_t*>(d_ple_emb.ptr),
                                        static_cast<uint16_t*>(d_ple_vals.ptr), nullptr, B, D, 2048,
                                        stream),
                     "ple_v_val"))
            return false;
          if (!check(qwen4::launch_ple_mix_readonly(
                         static_cast<const uint16_t*>(d_ple_keys.ptr),
                         static_cast<const uint16_t*>(d_ple_vals.ptr),
                         static_cast<const uint16_t*>(d_h.ptr), lw.ple.norm_key, lw.ple.norm_query,
                         lw.ple.norm_conv, lw.ple.conv_w,
                         static_cast<const uint16_t*>(ple_state.conv_tail.ptr),
                         static_cast<uint16_t*>(d_ple_norm_gated.ptr),
                         static_cast<uint16_t*>(d_h.ptr), d_ple_ws.ptr, eps, B, S, D, taps, dil,
                         stream),
                     "ple_v_mix_ro"))
            return false;
          return true;
        })) return false;
      }

      if (!mark(t_hc, [&]() { return run_hc(lw.attn_hc, B, err); })) return false;

      if (tap_mode != TapMode::MeanAfter && tap_layer_slot[i] >= 0) {
        if (!check(qwen4::launch_tap_copy_slot(static_cast<const uint16_t*>(d_mixed.ptr),
                                               static_cast<uint16_t*>(d_taps.ptr), B, D, num_taps,
                                               tap_layer_slot[i], stream),
                   "v_tap_copy"))
          return false;
      }

      if (lw.is_qsa) {
        const auto& q = lw.qsa;
        auto& qs = qsa_states[i];
        if (!mark(t_qsa_proj, [&]() {
          if (!check(qwen4::launch_gemv(q.q_proj, static_cast<const uint16_t*>(d_mixed.ptr),
                                        static_cast<uint16_t*>(d_qkv.ptr), nullptr, B,
                                        2 * qsa_cfg.heads * qsa_cfg.head_dim, D, stream),
                     "v_qsa_q"))
            return false;
          if (!check(qwen4::launch_gemv(q.k_proj, static_cast<const uint16_t*>(d_mixed.ptr),
                                        static_cast<uint16_t*>(d_k_new.ptr), nullptr, B,
                                        qsa_cfg.kv_heads * qsa_cfg.head_dim, D, stream),
                     "v_qsa_k"))
            return false;
          if (!check(qwen4::launch_gemv(q.v_proj, static_cast<const uint16_t*>(d_mixed.ptr),
                                        static_cast<uint16_t*>(d_v_new.ptr), nullptr, B,
                                        qsa_cfg.kv_heads * qsa_cfg.head_dim, D, stream),
                     "v_qsa_v"))
            return false;
          if (!check(qwen4::launch_gemv(q.index_qk, static_cast<const uint16_t*>(d_mixed.ptr),
                                        static_cast<uint16_t*>(d_idx_qk.ptr), nullptr, B,
                                        (qsa_cfg.index_heads + 1) * qsa_cfg.index_head_dim, D,
                                        stream),
                     "v_qsa_idx"))
            return false;
          return true;
        })) return false;
        if (!mark(t_qsa_kern, [&]() {
          return check(qwen4::launch_qsa_verify_devpos(
                         static_cast<const uint16_t*>(d_qkv.ptr),
                         static_cast<const uint16_t*>(d_k_new.ptr),
                         static_cast<const uint16_t*>(d_v_new.ptr),
                         static_cast<const uint16_t*>(d_idx_qk.ptr), q.q_norm, q.k_norm, q.idx_q_norm,
                         q.idx_k_norm, static_cast<uint16_t*>(qs.k_cache.ptr),
                         static_cast<uint16_t*>(qs.v_cache.ptr),
                         static_cast<uint16_t*>(qs.idx_k_cache.ptr), static_cast<uint16_t*>(d_z.ptr),
                         d_qsa_ws.ptr, static_cast<const int32_t*>(d_pos.ptr), B, opts.max_ctx,
                         qsa_cfg, stream, static_cast<const int32_t*>(d_rope_delta.ptr)),
                     "qsa_verify_devpos");
        })) return false;
        if (!mark(t_qsa_proj, [&]() {
          return check(qwen4::launch_gemv(q.o_proj, static_cast<const uint16_t*>(d_z.ptr),
                                        static_cast<uint16_t*>(d_branch.ptr), nullptr, B, D,
                                        qsa_cfg.heads * qsa_cfg.head_dim, stream),
                     "v_qsa_o");
        })) return false;
      } else {
        const auto& g = lw.gdn;
        auto& gs = gdn_states[i];
        if (!mark(t_gdn_proj, [&]() {
          if (!check(qwen4::launch_gemv(g.in_qkv, static_cast<const uint16_t*>(d_mixed.ptr),
                                        static_cast<uint16_t*>(gs.v_qkv.ptr), nullptr, B, C_gdn, D,
                                        stream),
                     "v_gdn_qkv"))
            return false;
          if (!check(qwen4::launch_gemv(g.in_z, static_cast<const uint16_t*>(d_mixed.ptr),
                                        static_cast<uint16_t*>(d_z.ptr), nullptr, B, NV * 128, D,
                                        stream),
                     "v_gdn_z"))
            return false;
          if (!check(qwen4::launch_gemv(g.in_a, static_cast<const uint16_t*>(d_mixed.ptr),
                                        static_cast<uint16_t*>(gs.v_a.ptr), nullptr, B, NV, D,
                                        stream),
                     "v_gdn_a"))
            return false;
          if (!check(qwen4::launch_gemv(g.in_b, static_cast<const uint16_t*>(d_mixed.ptr),
                                        static_cast<uint16_t*>(gs.v_b.ptr), nullptr, B, NV, D,
                                        stream),
                     "v_gdn_b"))
            return false;
          return true;
        })) return false;
        if (!mark(t_gdn_kern, [&]() {
          return check(qwen4::launch_gdn_verify(
                         static_cast<const uint16_t*>(gs.v_qkv.ptr),
                         static_cast<const uint16_t*>(d_z.ptr),
                         static_cast<const uint16_t*>(gs.v_b.ptr),
                         static_cast<const uint16_t*>(gs.v_a.ptr),
                         static_cast<const uint16_t*>(gs.conv_tail.ptr), g.conv_w, g.a_log, g.dt_bias,
                         g.norm_w, eps, static_cast<const float*>(gs.state.ptr),
                         static_cast<uint16_t*>(d_z.ptr), B, NK, NV, /*gate_sigmoid=*/1, g.flags,
                         stream),
                     "gdn_verify");
        })) return false;
        if (!mark(t_gdn_proj, [&]() {
          return check(qwen4::launch_gemv(g.out_proj, static_cast<const uint16_t*>(d_z.ptr),
                                        static_cast<uint16_t*>(d_branch.ptr), nullptr, B, D, NV * 128,
                                        stream),
                     "v_gdn_out");
        })) return false;
      }

      if (!mark(t_wb, [&]() {
        return check(qwen4::launch_hc_writeback(
                       static_cast<const uint16_t*>(d_h.ptr),
                       static_cast<const uint16_t*>(d_branch.ptr),
                       static_cast<const uint16_t*>(d_hc_inj.ptr), static_cast<uint16_t*>(d_h.ptr), B,
                       D, S, /*round_mid=*/0, stream),
                   "v_attn_wb");
      })) return false;

      if (!mark(t_hc, [&]() { return run_hc(lw.mlp_hc, B, err); })) return false;

      if (!mark(t_router, [&]() {
        if (!check(qwen4::launch_gemv(lw.router, static_cast<const uint16_t*>(d_mixed.ptr),
                                      static_cast<uint16_t*>(d_router_log.ptr), nullptr, B, E, D,
                                      stream),
                   "v_moe_router"))
          return false;
        return check(qwen4::launch_moe_route(static_cast<const uint16_t*>(d_router_log.ptr),
                                           static_cast<int32_t*>(d_picks.ptr),
                                           static_cast<uint16_t*>(d_weights.ptr), B, E, top_k,
                                           stream),
                   "v_moe_route");
      })) return false;
      if (!mark(t_moe_fwd, [&]() {
        return check(qwen4::launch_moe_nvfp4_forward(
                       static_cast<const uint16_t*>(d_mixed.ptr),
                       static_cast<const int32_t*>(d_picks.ptr),
                       static_cast<const uint16_t*>(d_weights.ptr), lw.experts, lw.shared_gate,
                       lw.shared_up, lw.shared_down, lw.shared_expert_gate,
                       static_cast<uint16_t*>(d_branch.ptr), d_moe_ws.ptr, B, D, MI, SI, top_k,
                       stream),
                   "v_moe_forward");
      })) return false;
      if (!mark(t_wb, [&]() {
        return check(qwen4::launch_hc_writeback(
                       static_cast<const uint16_t*>(d_h.ptr),
                       static_cast<const uint16_t*>(d_branch.ptr),
                       static_cast<const uint16_t*>(d_hc_inj.ptr), static_cast<uint16_t*>(d_h.ptr), B,
                       D, S, /*round_mid=*/0, stream),
                   "v_mlp_wb");
      })) return false;

      if (tap_mode == TapMode::MeanAfter && tap_layer_slot[i] >= 0) {
        if (!check(qwen4::launch_tap_mean_streams_slot(
                       static_cast<const uint16_t*>(d_h.ptr), static_cast<uint16_t*>(d_taps.ptr), B,
                       D, S, num_taps, tap_layer_slot[i], stream),
                   "v_tap_mean"))
          return false;
      }
    }
    if (detail_prof) {
      std::fprintf(stderr,
                   "VERIFY_LAYERS_BREAKDOWN_MS: ple=%.2f hc=%.2f gdn_proj=%.2f gdn_kern=%.2f "
                   "qsa_proj=%.2f qsa_kern=%.2f router=%.2f moe_fwd=%.2f wb=%.2f\n",
                   t_ple, t_hc, t_gdn_proj, t_gdn_kern, t_qsa_proj, t_qsa_kern, t_router,
                   t_moe_fwd, t_wb);
    }

    // Full-vocab target readout for ALL B rows (100% lossless!)
    if (ev) cudaEventRecord(ev[2], stream);
    if (!run_hc(readout_hc, B, err)) return false;
    if (!check(qwen4::launch_gemv(lm_head, static_cast<const uint16_t*>(d_mixed.ptr),
                                  static_cast<uint16_t*>(d_logits.ptr), nullptr, B, V, D, stream),
               "v_lm_head"))
      return false;
    if (!check(qwen4::launch_argmax_bf16(static_cast<const uint16_t*>(d_logits.ptr),
                                         static_cast<int32_t*>(d_argmax_id.ptr), B, V, stream),
               "v_argmax"))
      return false;

    // --- 3. Exact Greedy Acceptance ---
    if (ev) cudaEventRecord(ev[3], stream);
    auto* d_acc_cnt = static_cast<int32_t*>(d_spec_out.ptr);
    auto* d_acc_toks = d_acc_cnt + 1;
    if (!check(qwen4::launch_spec_accept_greedy(
                   static_cast<const int32_t*>(d_tokens.ptr),
                   static_cast<const int32_t*>(d_argmax_id.ptr), d_acc_cnt, d_acc_toks,
                   static_cast<int32_t*>(d_next_anchor.ptr), B, stream),
               "spec_accept"))
      return false;

    // --- 4. Zero-Snapshot Commit + DFlash2 Context KV Append + Advance Position ---
    for (int i = 0; i < L; ++i) {
      if (!layers[i].is_qsa) {
        const auto& g = layers[i].gdn;
        auto& gs = gdn_states[i];
        if (!check(qwen4::launch_gdn_commit(
                       static_cast<const uint16_t*>(gs.v_qkv.ptr),
                       static_cast<const uint16_t*>(gs.v_b.ptr),
                       static_cast<const uint16_t*>(gs.v_a.ptr),
                       static_cast<uint16_t*>(gs.conv_tail.ptr), g.conv_w, g.a_log, g.dt_bias,
                       static_cast<float*>(gs.state.ptr), d_acc_cnt, B, NK, NV, g.flags, stream),
                   "gdn_commit"))
          return false;
      }
    }
    if (ple_layer >= 0) {
      int taps = static_cast<int>(cfg.ple_conv_kernel_size > 0 ? cfg.ple_conv_kernel_size : 4);
      int dil = static_cast<int>(cfg.ngram_size > 0 ? cfg.ngram_size : 3);
      if (!check(qwen4::launch_ple_commit(static_cast<const int32_t*>(d_tokens.ptr),
                                          static_cast<const uint16_t*>(d_ple_norm_gated.ptr),
                                          d_acc_cnt, static_cast<int32_t*>(d_ple_hist2.ptr),
                                          static_cast<uint16_t*>(ple_state.conv_tail.ptr), B, S, D,
                                          taps, dil, stream),
                 "ple_commit"))
        return false;
    }

    // Append accepted target taps into DFlash2 context KV rings at positions [*d_pos .. *d_pos + acc - 1]
    if (ev) cudaEventRecord(ev[4], stream);
    if (!enqueue_dflash2_ctx_append(static_cast<const int32_t*>(d_pos.ptr), 0, d_acc_cnt, B, err))
      return false;

    // Advance *d_pos += accepted and copy next anchor for next round!
    if (!check(qwen4::launch_advance_pos_dev(static_cast<int32_t*>(d_pos.ptr), d_acc_cnt, stream),
               "advance_pos_dev"))
      return false;
    if (!check(qwen4::launch_copy_token(static_cast<const int32_t*>(d_next_anchor.ptr),
                                        static_cast<int32_t*>(d_anchor.ptr), stream),
               "copy_next_anchor"))
      return false;
    if (ev) cudaEventRecord(ev[5], stream);
    return true;
  }

  bool capture_decode_graph(std::string& err) {
    cudaStreamSynchronize(stream);
    *h_tok_in = 0;
    cudaMemcpyAsync(d_tokens.ptr, h_tok_in, sizeof(int32_t), cudaMemcpyHostToDevice, stream);
    if (!enqueue_forward(1, /*devpos_decode=*/true, /*compute_next=*/true, /*capture_taps=*/false,
                         err))
      return false;
    cudaStreamSynchronize(stream);
    reset();

    cudaError_t ce = cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed);
    if (ce != cudaSuccess) {
      err = std::string("cudaStreamBeginCapture failed: ") + cudaGetErrorString(ce);
      return false;
    }
    bool ok = enqueue_forward(1, /*devpos_decode=*/true, /*compute_next=*/true,
                              /*capture_taps=*/false, err);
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

  bool capture_spec_graph(int B, cudaGraph_t& out_graph, cudaGraphExec_t& out_exec,
                          std::string& err) {
    cudaStreamSynchronize(stream);
    // Warm up eagerly once with pos=1 so all modules/lazy loads are resolved
    *h_tok_in = 0;
    int32_t p1 = 1;
    cudaMemcpyAsync(d_pos.ptr, &p1, sizeof(int32_t), cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(d_anchor.ptr, h_tok_in, sizeof(int32_t), cudaMemcpyHostToDevice, stream);
    if (!enqueue_spec_round(B, err)) return false;
    cudaStreamSynchronize(stream);
    reset();

    cudaError_t ce = cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed);
    if (ce != cudaSuccess) {
      err = std::string("cudaStreamBeginCapture(spec) failed: ") + cudaGetErrorString(ce);
      return false;
    }
    bool ok = enqueue_spec_round(B, err);
    ce = cudaStreamEndCapture(stream, &out_graph);
    if (!ok || ce != cudaSuccess || !out_graph) {
      if (err.empty())
        err = std::string("cudaStreamEndCapture(spec) failed: ") + cudaGetErrorString(ce);
      return false;
    }
    ce = cudaGraphInstantiate(&out_exec, out_graph, 0);
    if (ce != cudaSuccess) {
      err = std::string("cudaGraphInstantiate(spec) failed: ") + cudaGetErrorString(ce);
      cudaGraphDestroy(out_graph);
      out_graph = nullptr;
      return false;
    }
    return true;
  }

  bool prefill_chunk(const uint32_t* tokens, int rows, bool compute_next, uint32_t& next_token,
                     std::string& err, const int32_t* vis_slot_chunk = nullptr,
                     const int32_t* mrope_chunk = nullptr) {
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

    const int chunk_pos0 = pos;
    cudaMemcpyAsync(d_tokens.ptr, h_toks.data(), rows * sizeof(int32_t), cudaMemcpyHostToDevice,
                    stream);
    if (ple_layer >= 0) {
      cudaMemcpyAsync(d_ngram_toks.ptr, h_ngrams.data(), rows * 3 * sizeof(int32_t),
                      cudaMemcpyHostToDevice, stream);
    }
    if (vis_slot_chunk != nullptr) {
      cudaMemcpyAsync(d_vis_slot_idx.ptr, vis_slot_chunk, rows * sizeof(int32_t),
                      cudaMemcpyHostToDevice, stream);
    }
    if (mrope_chunk != nullptr) {
      cudaMemcpyAsync(d_mrope_pos.ptr, mrope_chunk, static_cast<size_t>(rows) * 3 * sizeof(int32_t),
                      cudaMemcpyHostToDevice, stream);
    }
    if (!enqueue_forward(rows, /*devpos_decode=*/false, compute_next,
                         /*capture_taps=*/dflash2_ready, err, vis_slot_chunk != nullptr,
                         mrope_chunk != nullptr))
      return false;
    if (dflash2_ready) {
      if (!enqueue_dflash2_ctx_append(nullptr, chunk_pos0, nullptr, rows, err)) return false;
    }
    pos += rows;

    if (!compute_next) return true;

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
      if (!enqueue_forward(1, /*devpos_decode=*/true, /*compute_next=*/true,
                           /*capture_taps=*/false, err))
        return false;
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

  bool run_spec_round_once(int cur_w, int& accepted_out, int32_t* out_tokens, std::string& err) {
    static const bool kProf = (std::getenv("BLACKFOLD_PROFILE_ROUND") != nullptr &&
                               std::getenv("BLACKFOLD_PROFILE_ROUND")[0] == '1');
    if (kProf && stats.spec_rounds == 1) {
      // Measure eager stage breakdown once on Round 2 (warm caches)
      cudaEvent_t ev[6];
      for (int i = 0; i < 6; ++i) cudaEventCreate(&ev[i]);
      cudaEventRecord(ev[0], stream);
      if (!enqueue_spec_round(cur_w, err, ev, /*detail_prof=*/true)) return false;
      cudaMemcpyAsync(h_spec_out, d_spec_out.ptr,
                      static_cast<size_t>(1 + cur_w) * sizeof(int32_t),
                      cudaMemcpyDeviceToHost, stream);
      cudaStreamSynchronize(stream);
      float ms[5];
      for (int i = 0; i < 5; ++i) cudaEventElapsedTime(&ms[i], ev[i], ev[i + 1]);
      for (int i = 0; i < 6; ++i) cudaEventDestroy(ev[i]);
      std::fprintf(stderr,
                   "ROUND_PROFILE_MS: draft=%.2f verify_layers=%.2f verify_head=%.2f "
                   "commit_gdn_ple=%.2f ctx_append=%.2f total=%.2f (W=%d acc=%d)\n",
                   ms[0], ms[1], ms[2], ms[3], ms[4], ms[0] + ms[1] + ms[2] + ms[3] + ms[4],
                   cur_w, h_spec_out[0]);
      int acc = h_spec_out[0];
      accepted_out = acc;
      for (int i = 0; i < acc; ++i) out_tokens[i] = h_spec_out[1 + i];
      pos += acc;
      stats.spec_rounds += 1;
      stats.spec_accepted_tokens += acc;
      stats.spec_avg_accept =
          static_cast<double>(stats.spec_accepted_tokens) / static_cast<double>(stats.spec_rounds);
      return true;
    }
    cudaGraphExec_t exec = (cur_w == 4 && spec_graph_exec_w4) ? spec_graph_exec_w4
                           : (cur_w == draft_block ? spec_graph_exec : nullptr);
    if (exec) {
      cudaError_t ce = cudaGraphLaunch(exec, stream);
      if (ce != cudaSuccess) {
        err = std::string("cudaGraphLaunch(spec) failed: ") + cudaGetErrorString(ce);
        return false;
      }
    } else {
      if (!enqueue_spec_round(cur_w, err, nullptr)) return false;
    }
    cudaMemcpyAsync(h_spec_out, d_spec_out.ptr, static_cast<size_t>(1 + cur_w) * sizeof(int32_t),
                    cudaMemcpyDeviceToHost, stream);
    cudaError_t ce = cudaStreamSynchronize(stream);
    if (ce != cudaSuccess) {
      err = std::string("cudaStreamSynchronize(spec) failed: ") + cudaGetErrorString(ce);
      return false;
    }
    int acc = h_spec_out[0];
    if (acc < 1 || acc > cur_w) {
      err = "invalid speculative accepted count: " + std::to_string(acc);
      return false;
    }
    accepted_out = acc;
    for (int i = 0; i < acc; ++i) out_tokens[i] = h_spec_out[1 + i];
    pos += acc;
    stats.spec_rounds += 1;
    stats.spec_accepted_tokens += acc;
    stats.spec_avg_accept =
        static_cast<double>(stats.spec_accepted_tokens) / static_cast<double>(stats.spec_rounds);
    return true;
  }
};

Qwen4Engine::Qwen4Engine() : impl_(std::make_unique<Impl>()) {}
Qwen4Engine::~Qwen4Engine() = default;

bool Qwen4Engine::load(const std::string& model_dir, const Qwen4EngineOptions& opts,
                       std::string& err) {
  return impl_->load(model_dir, opts, err);
}

void Qwen4Engine::reset() { impl_->reset(); }

bool Qwen4Engine::prefill(const std::vector<uint32_t>& tokens, uint32_t& next_token,
                          std::string& err) {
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
  if (max_new_tokens <= 0) return true;

  uint32_t tok = 0;
  if (!prefill(prompt_tokens, tok, err)) return false;

  auto t0 = Clock::now();
  const uint32_t eos = static_cast<uint32_t>(eos_token_id());
  auto is_stop = [&](uint32_t t) { return t == eos || t == 248046u /* <|im_end|> */; };

  // Emit first token produced by prefill
  generated.push_back(tok);
  bool keep_going = (!on_token || on_token(tok)) && !is_stop(tok) &&
                    static_cast<int>(generated.size()) < max_new_tokens;

  if (keep_going && impl_->dflash2_ready) {
    // Seed device anchor for Round 1
    *impl_->h_tok_in = static_cast<int32_t>(tok);
    cudaMemcpyAsync(impl_->d_anchor.ptr, impl_->h_tok_in, sizeof(int32_t), cudaMemcpyHostToDevice,
                    impl_->stream);

    int32_t round_toks[16];
    int cur_w = impl_->draft_block;
    double ewma_acc = static_cast<double>(cur_w) * 0.5;
    const bool can_adapt = impl_->opts.adaptive_w && impl_->draft_block > 4 &&
                           impl_->spec_graph_exec_w4 != nullptr;
    while (keep_going && impl_->pos + cur_w <= impl_->opts.max_ctx) {
      int acc = 0;
      if (!impl_->run_spec_round_once(cur_w, acc, round_toks, err)) return false;
      if (can_adapt) {
        ewma_acc = 0.6 * static_cast<double>(acc) + 0.4 * ewma_acc;
        if (cur_w == impl_->draft_block && ewma_acc < 2.6) {
          cur_w = 4;
        } else if (cur_w == 4 && acc == 4) {
          cur_w = impl_->draft_block;
          ewma_acc = 4.0;
        }
      }
      for (int i = 0; i < acc; ++i) {
        uint32_t t = static_cast<uint32_t>(round_toks[i]);
        tok = t;
        generated.push_back(t);
        if (on_token && !on_token(t)) {
          keep_going = false;
          break;
        }
        if (is_stop(t) || static_cast<int>(generated.size()) >= max_new_tokens) {
          keep_going = false;
          break;
        }
      }
    }
  }

  // Serial W=1 decode (either drafter disabled, or final tail near max_ctx)
  while (keep_going) {
    uint32_t next = 0;
    if (!decode_step(tok, next, err)) return false;
    tok = next;
    generated.push_back(tok);
    if (on_token && !on_token(tok)) break;
    if (is_stop(tok) || static_cast<int>(generated.size()) >= max_new_tokens) break;
  }

  impl_->stats.decode_ms = elapsed_ms(t0);
  impl_->stats.generated_tokens = static_cast<int>(generated.size());
  return true;
}

bool Qwen4Engine::has_vision() const { return impl_->vision.is_loaded(); }

bool Qwen4Engine::encode_image(const uint8_t* data, size_t len, EncodedImage& out,
                               std::string& err) {
  if (!impl_->vision.is_loaded()) {
    err = "vision encoder not loaded";
    return false;
  }
  return impl_->vision.encode_image_bytes(data, len, out, err);
}

bool Qwen4Engine::prefill_multimodal(const std::vector<uint32_t>& tokens,
                                     const std::vector<int32_t>& vis_slot_idx,
                                     const std::vector<uint16_t>& vis_embeds_bf16,
                                     const std::vector<int32_t>& mrope_pos_3d,
                                     int32_t post_prefill_rope_delta, uint32_t& next_token,
                                     std::string& err) {
  if (tokens.empty()) {
    err = "empty prompt";
    return false;
  }
  const int n = static_cast<int>(tokens.size());
  if (static_cast<int>(vis_slot_idx.size()) != n ||
      static_cast<int>(mrope_pos_3d.size()) != n * 3) {
    err = "multimodal metadata size mismatch";
    return false;
  }
  const size_t vis_bytes = vis_embeds_bf16.size() * sizeof(uint16_t);
  if (vis_bytes > 0) {
    if (impl_->d_vis_embeds.bytes < vis_bytes) {
      if (!impl_->d_vis_embeds.alloc(vis_bytes, err)) return false;
    }
    cudaError_t ce = cudaMemcpyAsync(impl_->d_vis_embeds.ptr, vis_embeds_bf16.data(), vis_bytes,
                                     cudaMemcpyHostToDevice, impl_->stream);
    if (ce != cudaSuccess) {
      err = std::string("cudaMemcpyAsync(vis_embeds) failed: ") + cudaGetErrorString(ce);
      return false;
    }
  }
  auto t0 = Clock::now();
  impl_->rope_delta = 0;
  impl_->sync_dev_state_from_host();
  const int chunk = impl_->opts.max_batch_rows;
  for (int off = 0; off < n; off += chunk) {
    int rows = std::min(chunk, n - off);
    bool last = (off + rows == n);
    if (!impl_->prefill_chunk(tokens.data() + off, rows, last, next_token, err,
                              vis_bytes > 0 ? (vis_slot_idx.data() + off) : nullptr,
                              mrope_pos_3d.data() + static_cast<size_t>(off) * 3)) {
      return false;
    }
  }
  impl_->rope_delta = post_prefill_rope_delta;
  impl_->sync_dev_state_from_host();
  cudaStreamSynchronize(impl_->stream);
  impl_->stats.prefill_ms = elapsed_ms(t0);
  impl_->stats.prompt_tokens = n;
  return true;
}

bool Qwen4Engine::generate_greedy_multimodal(const std::vector<uint32_t>& prompt_tokens,
                                             const std::vector<int32_t>& vis_slot_idx,
                                             const std::vector<uint16_t>& vis_embeds_bf16,
                                             const std::vector<int32_t>& mrope_pos_3d,
                                             int32_t post_prefill_rope_delta, int max_new_tokens,
                                             const std::function<bool(uint32_t)>& on_token,
                                             std::vector<uint32_t>& generated, std::string& err) {
  generated.clear();
  if (max_new_tokens <= 0) return true;

  uint32_t tok = 0;
  if (!prefill_multimodal(prompt_tokens, vis_slot_idx, vis_embeds_bf16, mrope_pos_3d,
                          post_prefill_rope_delta, tok, err)) {
    return false;
  }

  auto t0 = Clock::now();
  const uint32_t eos = static_cast<uint32_t>(eos_token_id());
  auto is_stop = [&](uint32_t t) { return t == eos || t == 248046u /* <|im_end|> */; };

  generated.push_back(tok);
  bool keep_going = (!on_token || on_token(tok)) && !is_stop(tok) &&
                    static_cast<int>(generated.size()) < max_new_tokens;

  if (keep_going && impl_->dflash2_ready) {
    *impl_->h_tok_in = static_cast<int32_t>(tok);
    cudaMemcpyAsync(impl_->d_anchor.ptr, impl_->h_tok_in, sizeof(int32_t), cudaMemcpyHostToDevice,
                    impl_->stream);

    int32_t round_toks[16];
    int cur_w = impl_->draft_block;
    double ewma_acc = static_cast<double>(cur_w) * 0.5;
    const bool can_adapt = impl_->opts.adaptive_w && impl_->draft_block > 4 &&
                           impl_->spec_graph_exec_w4 != nullptr;
    while (keep_going && impl_->pos + cur_w <= impl_->opts.max_ctx) {
      int acc = 0;
      if (!impl_->run_spec_round_once(cur_w, acc, round_toks, err)) return false;
      if (can_adapt) {
        ewma_acc = 0.6 * static_cast<double>(acc) + 0.4 * ewma_acc;
        if (cur_w == impl_->draft_block && ewma_acc < 2.6) {
          cur_w = 4;
        } else if (cur_w == 4 && acc == 4) {
          cur_w = impl_->draft_block;
          ewma_acc = 4.0;
        }
      }
      for (int i = 0; i < acc; ++i) {
        uint32_t t = static_cast<uint32_t>(round_toks[i]);
        tok = t;
        generated.push_back(t);
        if (on_token && !on_token(t)) {
          keep_going = false;
          break;
        }
        if (is_stop(t) || static_cast<int>(generated.size()) >= max_new_tokens) {
          keep_going = false;
          break;
        }
      }
    }
  }

  while (keep_going) {
    uint32_t next = 0;
    if (!decode_step(tok, next, err)) return false;
    tok = next;
    generated.push_back(tok);
    if (on_token && !on_token(tok)) break;
    if (is_stop(tok) || static_cast<int>(generated.size()) >= max_new_tokens) break;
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
