// M1 40-layer Qwen4-35B-A3B Blackwell CUDA engine (serial exact greedy decode + chunked prefill).
#include "blackfold/qwen4_engine.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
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

  bool upload(const void* src, size_t n, std::string& err) {
    if (!alloc(n, err)) return false;
    if (n == 0) return true;
    cudaError_t ce = cudaMemcpy(ptr, src, n, cudaMemcpyHostToDevice);
    if (ce != cudaSuccess) {
      err = std::string("cudaMemcpy H2D failed: ") + cudaGetErrorString(ce);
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
  std::vector<DevAlloc> pool;  // Owns every device weight buffer

  const uint16_t* embed_w = nullptr;
  qwen4::Weight lm_head;
  HcWeights readout_hc;
  std::vector<LayerWeights> layers;

  // Per-layer runtime states
  std::vector<GdnState> gdn_states;
  std::vector<QsaState> qsa_states;
  PleState ple_state;
  int ple_layer = -1;
  int top_k = 8;
  int pos = 0;

  // Scratch activation buffers (sized for opts.max_batch_rows)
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
  DevAlloc d_qkv;         // [R, C_gdn] BF16 (also reused for q_gate [R, 8192])
  DevAlloc d_z;           // [R, NV*128] BF16 (also reused for attn_out [R, 4096])
  DevAlloc d_a;           // [R, NV] BF16
  DevAlloc d_b;           // [R, NV] BF16
  DevAlloc d_k_new;       // [R, kv_heads*head_dim] BF16
  DevAlloc d_v_new;       // [R, kv_heads*head_dim] BF16
  DevAlloc d_idx_qk;      // [R, (idx_h+1)*idx_dim] BF16
  DevAlloc d_router_log;  // [R, E] BF16
  DevAlloc d_picks;       // [R, top_k] int32
  DevAlloc d_weights;     // [R, top_k] BF16
  DevAlloc d_logits;      // [1, vocab] BF16 (only last row needs LM head!)
  DevAlloc d_argmax_id;   // [1] int32
  DevAlloc d_qsa_ws;
  DevAlloc d_ple_ws;
  DevAlloc d_moe_ws;

  qwen4::QsaConfig qsa_cfg;

  ~Impl() {
    if (stream) {
      cudaStreamSynchronize(stream);
      cudaStreamDestroy(stream);
      stream = nullptr;
    }
  }

  template <typename T>
  const T* upload_raw(const void* src, size_t bytes, std::string& err) {
    DevAlloc a;
    if (!a.upload(src, bytes, err)) return nullptr;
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
    return upload_raw<float>(tmp.data(), count * sizeof(float), err);
  }

  bool load_linear(const std::string& prefix, qwen4::Weight& out, std::string& err) {
    const TensorView* w = store.find(prefix + ".weight");
    if (!w) {
      err = "missing weight: " + prefix + ".weight";
      return false;
    }
    if (w->dtype == DType::BF16) {
      out.format = qwen4::WeightFormat::BF16;
      out.weight = upload_raw<uint16_t>(w->data, w->nbytes, err);
      out.scale = nullptr;
      out.global_scale = 1.0f;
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
      return true;
    }
    err = "unsupported weight dtype for " + prefix;
    return false;
  }

  bool load_hc(const std::string& prefix, bool has_inject, HcWeights& hc, std::string& err) {
    hc.norm_w = upload_bf16_tensor(prefix + ".hc_norm.weight", err);
    if (!hc.norm_w) return false;
    if (!load_linear(prefix + ".input_mix_weight_down", hc.down, err)) return false;
    if (!load_linear(prefix + ".input_mix_weight_up", hc.up, err)) return false;
    hc.has_inject = has_inject;
    if (has_inject) {
      if (!load_linear(prefix + ".block_inject_weight", hc.inject, err)) return false;
    }
    return true;
  }

  bool load_experts(int layer_idx, const std::string& lpre, qwen4::ExpertTable& tbl,
                    std::string& err) {
    const int E = static_cast<int>(cfg.num_experts);
    tbl.num_experts = E;
    std::vector<const uint8_t*> gw(E), gs(E), uw(E), us(E), dw(E), ds(E);
    std::vector<float> ggs(E), ugs(E), dgs(E);

    // Pack all 256 experts' gate/up/down into 6 contiguous device buffers per layer (fast + low frag).
    auto pack_proj = [&](const char* proj, std::vector<const uint8_t*>& w_ptrs,
                         std::vector<const uint8_t*>& s_ptrs, std::vector<float>& gs_vals) -> bool {
      size_t total_w = 0, total_s = 0;
      std::vector<const TensorView*> wtv(E), stv(E);
      for (int e = 0; e < E; ++e) {
        std::string p = lpre + ".mlp.experts." + std::to_string(e) + "." + proj;
        wtv[e] = store.find(p + ".weight");
        stv[e] = store.find(p + ".weight_scale");
        const TensorView* s2 = store.find(p + ".weight_scale_2");
        if (!wtv[e] || !stv[e] || !s2) {
          err = "missing expert NVFP4 tensor at layer " + std::to_string(layer_idx) + " " + p;
          return false;
        }
        std::memcpy(&gs_vals[e], s2->data, sizeof(float));
        total_w += wtv[e]->nbytes;
        total_s += stv[e]->nbytes;
      }
      DevAlloc aw, as;
      if (!aw.alloc(total_w, err) || !as.alloc(total_s, err)) return false;
      auto* wbase = static_cast<uint8_t*>(aw.ptr);
      auto* sbase = static_cast<uint8_t*>(as.ptr);
      // Stage contiguously on host to issue one fast H2D memcpy per projection per layer.
      std::vector<uint8_t> hw(total_w), hs(total_s);
      size_t wo = 0, so = 0;
      for (int e = 0; e < E; ++e) {
        std::memcpy(hw.data() + wo, wtv[e]->data, wtv[e]->nbytes);
        std::memcpy(hs.data() + so, stv[e]->data, stv[e]->nbytes);
        w_ptrs[e] = wbase + wo;
        s_ptrs[e] = sbase + so;
        wo += wtv[e]->nbytes;
        so += stv[e]->nbytes;
      }
      if (cudaMemcpy(wbase, hw.data(), total_w, cudaMemcpyHostToDevice) != cudaSuccess ||
          cudaMemcpy(sbase, hs.data(), total_s, cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "cudaMemcpy failed uploading experts at layer " + std::to_string(layer_idx);
        return false;
      }
      stats.device_weight_bytes += total_w + total_s;
      pool.push_back(std::move(aw));
      pool.push_back(std::move(as));
      return true;
    };

    if (!pack_proj("gate_proj", gw, gs, ggs)) return false;
    if (!pack_proj("up_proj", uw, us, ugs)) return false;
    if (!pack_proj("down_proj", dw, ds, dgs)) return false;

    tbl.gate_w = upload_raw<const uint8_t*>(gw.data(), E * sizeof(const uint8_t*), err);
    tbl.gate_s = upload_raw<const uint8_t*>(gs.data(), E * sizeof(const uint8_t*), err);
    tbl.gate_gs = upload_raw<float>(ggs.data(), E * sizeof(float), err);
    tbl.up_w = upload_raw<const uint8_t*>(uw.data(), E * sizeof(const uint8_t*), err);
    tbl.up_s = upload_raw<const uint8_t*>(us.data(), E * sizeof(const uint8_t*), err);
    tbl.up_gs = upload_raw<float>(ugs.data(), E * sizeof(float), err);
    tbl.down_w = upload_raw<const uint8_t*>(dw.data(), E * sizeof(const uint8_t*), err);
    tbl.down_s = upload_raw<const uint8_t*>(ds.data(), E * sizeof(const uint8_t*), err);
    tbl.down_gs = upload_raw<float>(dgs.data(), E * sizeof(float), err);
    return tbl.gate_w && tbl.down_gs;
  }

  bool load_ple(const std::string& lpre, PleWeights& ple, std::string& err) {
    const std::string ppre = lpre + ".ple";
    if (!load_linear(ppre + ".key_proj", ple.key_proj, err)) return false;
    if (!load_linear(ppre + ".value_proj", ple.value_proj, err)) return false;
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
      sw[s] = upload_raw<uint8_t>(tw->data, tw->nbytes, err);
      if (!sw[s]) return false;
      ss[s] = upload_raw<uint8_t>(ts->data, ts->nbytes, err);
      if (!ss[s]) return false;
    }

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
    if (!load_linear("lm_head", lm_head, err)) return false;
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

    for (int i = 0; i < L; ++i) {
      std::string lpre = pre + "layers." + std::to_string(i);
      LayerWeights& lw = layers[i];
      lw.is_qsa = (i < static_cast<int>(cfg.layer_types.size()) && cfg.layer_types[i] == "full_attention");

      if (!load_hc(lpre + ".attn_hyper_connection", true, lw.attn_hc, err)) return false;
      if (!load_hc(lpre + ".mlp_hyper_connection", true, lw.mlp_hc, err)) return false;

      if (lw.is_qsa) {
        std::string sp = lpre + ".self_attn";
        if (!load_linear(sp + ".q_proj", lw.qsa.q_proj, err)) return false;
        if (!load_linear(sp + ".k_proj", lw.qsa.k_proj, err)) return false;
        if (!load_linear(sp + ".v_proj", lw.qsa.v_proj, err)) return false;
        if (!load_linear(sp + ".o_proj", lw.qsa.o_proj, err)) return false;
        if (!load_linear(sp + ".indexer.index_qk_proj", lw.qsa.index_qk, err)) return false;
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
        if (!load_linear(lp + ".in_proj_qkv", lw.gdn.in_qkv, err)) return false;
        if (!load_linear(lp + ".in_proj_z", lw.gdn.in_z, err)) return false;
        if (!load_linear(lp + ".in_proj_a", lw.gdn.in_a, err)) return false;
        if (!load_linear(lp + ".in_proj_b", lw.gdn.in_b, err)) return false;
        if (!load_linear(lp + ".out_proj", lw.gdn.out_proj, err)) return false;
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

      if (!load_linear(lpre + ".mlp.gate", lw.router, err)) return false;
      if (!load_linear(lpre + ".mlp.shared_expert.gate_proj", lw.shared_gate, err)) return false;
      if (!load_linear(lpre + ".mlp.shared_expert.up_proj", lw.shared_up, err)) return false;
      if (!load_linear(lpre + ".mlp.shared_expert.down_proj", lw.shared_down, err)) return false;
      if (!load_linear(lpre + ".mlp.shared_expert_gate", lw.shared_expert_gate, err)) return false;
      if (!load_experts(i, lpre, lw.experts, err)) return false;
    }

    // Allocate reusable activation & workspace buffers
    const int R = opts.max_batch_rows;
    const int D = static_cast<int>(cfg.hidden_size);
    const int S = static_cast<int>(cfg.hc_count);
    const int W = D * S;
    const int LR = static_cast<int>(cfg.hc_lowrank);
    const int E = static_cast<int>(cfg.num_experts);
    const int MI = static_cast<int>(cfg.moe_intermediate_size);
    const int SI = static_cast<int>(cfg.shared_expert_intermediate_size);

    if (!d_tokens.alloc(R * sizeof(int32_t), err) ||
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
    return true;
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

  bool forward_chunk(const uint32_t* tokens, int rows, bool compute_next, uint32_t& next_token,
                     std::string& err) {
    if (rows <= 0 || rows > opts.max_batch_rows || pos + rows > opts.max_ctx) {
      err = "invalid chunk rows or max_ctx exceeded";
      return false;
    }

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

    // Prepare token IDs and PLE 3-gram inputs on host (matches ngram_geometry.zig exact history rule)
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

    auto check = [&](int rc, const char* what) -> bool {
      if (rc == 0) return true;
      err = std::string(what) + " failed (cuda rc=" + std::to_string(rc) + ")";
      return false;
    };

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

    pos += rows;
    if (!compute_next) return true;

    // Only the final row needs readout HC + LM head + argmax!
    const uint16_t* last_h = static_cast<const uint16_t*>(d_h.ptr) +
                             static_cast<size_t>(rows - 1) * S * D;
    // Copy last row into row 0 of d_h if rows > 1 so run_hc operates on 1 row cleanly
    if (rows > 1) {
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

    int32_t host_id = 0;
    cudaMemcpyAsync(&host_id, d_argmax_id.ptr, sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
    cudaError_t ce = cudaStreamSynchronize(stream);
    if (ce != cudaSuccess) {
      err = std::string("cudaStreamSynchronize failed: ") + cudaGetErrorString(ce);
      return false;
    }
    next_token = static_cast<uint32_t>(host_id);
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
    if (!impl_->forward_chunk(tokens.data() + off, rows, last, next_token, err)) return false;
  }
  impl_->stats.prefill_ms = elapsed_ms(t0);
  impl_->stats.prompt_tokens = n;
  return true;
}

bool Qwen4Engine::decode_step(uint32_t token_id, uint32_t& next_token, std::string& err) {
  return impl_->forward_chunk(&token_id, 1, true, next_token, err);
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
