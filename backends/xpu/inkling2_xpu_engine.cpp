// bf::inkling2::Inkling2Engine on Intel Arc Pro B-series (Battlemage Xe2) via Level Zero + inkling2_bmg.cl.
// Full 19 GB Inkling-2-Mini (24 layers, 3-pass looped core -> 48 visits, 128 NVFP4 experts) fits
// completely inside Arc Pro B65's 32 GiB VRAM with Level Zero in-order CommandList graph replay
// for W=1 decode and Battlemage Xe2 XMX DPAS GEMM for prefill.
#include "blackfold/inkling2_engine.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "blackfold/safetensors.hpp"
#include "blackfold/xpu_runtime.hpp"

namespace bf::inkling2 {
namespace {

using xpu::Buffer;
using xpu::Dim3;
using xpu::Kernel;
using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

inline int32_t I(long long v) { return static_cast<int32_t>(v); }
inline int64_t L(long long v) { return static_cast<int64_t>(v); }
inline uint32_t cdiv(long long a, long long b) { return static_cast<uint32_t>((a + b - 1) / b); }
inline Dim3 D1(uint32_t x) { return Dim3{x, 1, 1}; }
inline Dim3 D2(uint32_t x, uint32_t y) { return Dim3{x, y, 1}; }
inline void* off(void* p, size_t bytes) { return static_cast<char*>(p) + bytes; }

struct ControllerW {
  void *down = nullptr, *forget = nullptr, *gain = nullptr;
};

struct Nvfp4Bank {
  void *codes = nullptr, *scales = nullptr, *amax = nullptr, *den = nullptr;
};

struct LayerW {
  void *wq = nullptr, *wk = nullptr, *wv = nullptr, *wr = nullptr, *wo = nullptr, *gate = nullptr;
  void *sink = nullptr, *q_scale = nullptr, *rel_scale = nullptr, *rel_proj = nullptr;
  void *k_conv = nullptr, *v_conv = nullptr, *k_dyn = nullptr, *v_dyn = nullptr;
  void *norms[3] = {nullptr, nullptr, nullptr};
  void *attn_conv = nullptr, *mlp_norm = nullptr, *mlp_conv = nullptr;
  void *router = nullptr, *router_bias = nullptr;
  Nvfp4Bank w13, w2;
  bool is_mxfp8 = false;
  ControllerW controllers[4];
};

struct VisitState {
  void *kc = nullptr, *vc = nullptr;
  void *conv_k = nullptr, *conv_v = nullptr, *conv_attn = nullptr, *conv_mlp = nullptr;
  size_t conv_kv_bytes = 0, conv_h_bytes = 0;
  uint32_t ring = 0;
};

struct Ink2Kernels {
  Kernel embed, mix_blocks, loop_ar, loop_messages, loop_gate_down, loop_gate_up, round_bf16, inc_pos;
  Kernel conv, attn_prep_dp, rel_table, attend_dp;
  Kernel router_dot, topk, moe_w13, moe_w2, moe_mxfp8_w13, moe_mxfp8_w2, moe_combine;
  Kernel gemv_bf16_r1, gemv_bf16_r1_f32, gemv_bf16_narrow, gemv_bf16, xmx_bf16;
  Kernel quantize_w8a16, gemv_w8a16_r1_f32, softcap_bf16, top1_f32;
};

}  // namespace

struct Inkling2Engine::Impl {
  Inkling2EngineOptions opts{};
  Inkling2Config cfg{};
  Plan plan{};
  bool loaded = false;

  xpu::Device dev;
  xpu::Module mod;
  Ink2Kernels K;
  std::vector<Buffer> pool;
  uint64_t weight_bytes = 0, kv_bytes = 0, ws_bytes = 0;

  void *embed = nullptr, *embed_norm = nullptr, *norm = nullptr, *output_query = nullptr;
  void *unembed = nullptr, *unembed_q8 = nullptr, *unembed_sc = nullptr;
  void *cross_qm = nullptr, *cross_kv = nullptr;
  std::vector<void*> attn_queries, mlp_queries;
  std::vector<LayerW> layers;
  std::vector<VisitState> visits;

  // Device workspaces
  uint32_t max_rows = 256;
  void *d_ids = nullptr, *d_pos = nullptr, *d_top1_id = nullptr;
  void *d_blocks_ptrs = nullptr;  // device array of 8 BF16 pointers
  void *d_blocks[kMaxBlocks] = {};
  void *d_partial_a = nullptr, *d_partial_b = nullptr;
  void *d_prelude = nullptr, *d_bank0 = nullptr, *d_bank1 = nullptr;
  void *d_raw = nullptr, *d_zeta = nullptr, *d_messages = nullptr;
  void *d_normed = nullptr, *d_t = nullptr;
  void *d_q_raw = nullptr, *d_k_raw = nullptr, *d_v_raw = nullptr, *d_rel_raw = nullptr;
  void *d_k_conv = nullptr, *d_v_conv = nullptr, *d_k_dyn = nullptr, *d_v_dyn = nullptr;
  void *d_gate = nullptr, *d_sink = nullptr;
  void *d_q_prep = nullptr, *d_rel_prep = nullptr, *d_rel_tab = nullptr;
  void *d_attn_heads = nullptr, *d_attn_out = nullptr;
  void *d_route_scores = nullptr, *d_route_pick = nullptr, *d_route_wts = nullptr;
  void *d_moe_h = nullptr, *d_moe_eo = nullptr, *d_moe_out = nullptr;
  void *d_hidden = nullptr, *d_logits = nullptr;

  Buffer h_ids, h_pos, h_top1, h_logits;
  bool graph_ready = false;
  xpu::CommandList decode_cl;
  uint32_t cur_pos = 0;

  ~Impl() {
    std::string e;
    if (dev.is_open()) dev.synchronize(e);
  }

  void* dalloc(size_t bytes, uint64_t& counter, std::string& err) {
    Buffer b = dev.alloc_device(std::max<size_t>(bytes, 16), err);
    if (!b) return nullptr;
    void* p = b.ptr();
    counter += b.bytes();
    pool.push_back(std::move(b));
    return p;
  }

  void* put_raw(const void* src, size_t bytes, std::string& err) {
    void* p = dalloc(bytes, weight_bytes, err);
    if (!p) return nullptr;
    if (bytes && !dev.upload(p, src, bytes, err)) return nullptr;
    return p;
  }

  void* put_tensor(const SafetensorsStore& st, const std::string& name, DType expected, std::string& err) {
    const TensorView* tv = st.find(name);
    if (!tv) {
      err = "missing tensor: " + name;
      return nullptr;
    }
    if (expected != DType::Unknown && tv->dtype != expected) {
      err = "unexpected dtype for tensor: " + name;
      return nullptr;
    }
    return put_raw(tv->data, tv->nbytes, err);
  }

  bool load_kernels(std::string& err) {
    const std::string src = xpu::locate_kernel_source("inkling2_bmg.cl");
    if (src.empty()) {
      err = "inkling2_bmg.cl not found (set BLACKFOLD_XPU_KERNELS)";
      return false;
    }
    if (!dev.load_module(src, xpu::kDefaultBuildOpts, mod, err)) return false;
    struct Item { Kernel* k; const char* name; };
    const Item items[] = {
        {&K.embed, "ink2_embed"},               {&K.mix_blocks, "ink2_mix_blocks"},
        {&K.loop_ar, "ink2_loop_ar"},           {&K.loop_messages, "ink2_loop_messages"},
        {&K.loop_gate_down, "ink2_loop_gate_down"}, {&K.loop_gate_up, "ink2_loop_gate_up"},
        {&K.round_bf16, "ink2_round_bf16_f32"}, {&K.inc_pos, "ink2_inc_pos"},
        {&K.conv, "ink2_conv"},                 {&K.attn_prep_dp, "ink2_attn_prep_dp"},
        {&K.rel_table, "ink2_rel_table"},       {&K.attend_dp, "ink2_attend_dp"},
        {&K.router_dot, "ink2_router_dot"},     {&K.topk, "ink2_topk"},
        {&K.moe_w13, "ink2_moe_nvfp4_w13"},     {&K.moe_w2, "ink2_moe_nvfp4_w2"},
        {&K.moe_mxfp8_w13, "ink2_moe_mxfp8_w13"}, {&K.moe_mxfp8_w2, "ink2_moe_mxfp8_w2"},
        {&K.moe_combine, "ink2_moe_combine"},   {&K.gemv_bf16_r1, "ink2_gemv_bf16_r1"},
        {&K.gemv_bf16_r1_f32, "ink2_gemv_bf16_r1_f32"}, {&K.gemv_bf16_narrow, "ink2_gemv_bf16_narrow"},
        {&K.gemv_bf16, "ink2_gemv_bf16"},       {&K.xmx_bf16, "ink2_xmx_gemm_bf16"},
        {&K.quantize_w8a16, "ink2_quantize_w8a16"}, {&K.gemv_w8a16_r1_f32, "ink2_gemv_w8a16_r1_f32"},
        {&K.softcap_bf16, "ink2_softcap_bf16"}, {&K.top1_f32, "ink2_top1_f32"},
    };
    for (const Item& it : items) {
      if (!mod.kernel(it.name, *it.k, err)) return false;
    }
    return true;
  }

  bool gemm_bf16(void* x, void* w, void* y, uint32_t rows, uint32_t n, uint32_t k, bool out_bf16,
                 std::string& err) {
    if (n <= 64u && k >= 512u && (k % 8u) == 0u) {
      return K.gemv_bf16_narrow.launch(D2(n, rows), D1(128), err, x, w, y, I(rows), I(n), I(k),
                                       I(out_bf16 ? 1 : 0));
    }
    if (rows == 1u) {
      if (out_bf16) return K.gemv_bf16_r1.launch(D1(cdiv(n, 16)), D1(128), err, x, w, y, I(n), I(k));
      return K.gemv_bf16_r1_f32.launch(D1(cdiv(n, 16)), D1(128), err, x, w, y, I(n), I(k));
    }
    if (out_bf16 && rows >= 8u && (k % 32u) == 0u) {
      return K.xmx_bf16.launch(D2(cdiv(n, 64), cdiv(rows, 32)), D1(128), err, x, w, y, I(rows), I(n), I(k));
    }
    for (uint32_t r0 = 0; r0 < rows; r0 += 8u) {
      const uint32_t rr = std::min<uint32_t>(8u, rows - r0);
      void* xp = off(x, static_cast<size_t>(r0) * k * 2u);
      void* yp = off(y, static_cast<size_t>(r0) * n * (out_bf16 ? 2u : 4u));
      if (!K.gemv_bf16.launch(D1(cdiv(n, 8)), D1(128), err, xp, w, yp, I(rr), I(n), I(k),
                              I(out_bf16 ? 1 : 0)))
        return false;
    }
    return true;
  }

  bool reset_state(std::string& err) {
    cur_pos = 0;
    *h_pos.as<int32_t>() = 0;
    if (!dev.copy(d_pos, h_pos.ptr(), 4, err)) return false;
    for (const VisitState& vs : visits) {
      if (!dev.fill(vs.conv_k, 0, vs.conv_kv_bytes, err) ||
          !dev.fill(vs.conv_v, 0, vs.conv_kv_bytes, err) ||
          !dev.fill(vs.conv_attn, 0, vs.conv_h_bytes, err) ||
          !dev.fill(vs.conv_mlp, 0, vs.conv_h_bytes, err))
        return false;
    }
    return dev.synchronize(err);
  }

  bool enqueue_forward(uint32_t rows, bool compute_last_logits, std::string& err) {
    const uint32_t H = cfg.hidden_size;
    const uint32_t QH = cfg.global_heads.q;
    const uint32_t KVH = cfg.global_heads.kv;
    const uint32_t q_w = QH * kHeadDim;
    const uint32_t kv_w = KVH * kHeadDim;
    const uint32_t rel_w = QH * cfg.d_rel;
    const uint32_t taps_w = KVH * kConvTaps;
    const float eps = cfg.rms_norm_eps;
    const size_t raw_stride = static_cast<size_t>(rows) * H * 4u;
    const size_t norm_stride = static_cast<size_t>(rows) * H * 2u;

    if (!K.embed.launch(D1(rows), D1(256), err, d_ids, embed, embed_norm, d_partial_a, I(H), eps))
      return false;

    void* partial = d_partial_a;
    void* next = d_partial_b;
    uint32_t n_blocks = 0;

    for (size_t vi = 0; vi < plan.visits.size(); ++vi) {
      const VisitPlan& visit = plan.visits[vi];
      const LayerPlan& lp = plan.layers[visit.layer];
      const LayerW& lw = layers[visit.layer];
      const VisitState& vs = visits[visit.cache_slot];

      if (cfg.is_loop() && visit.pass >= 2u && visit.layer == cfg.loop.core_start) {
        if (!dev.copy(partial, d_prelude, static_cast<size_t>(rows) * H * 2u, err)) return false;
        n_blocks = 1u;
      }

      const bool messages = visit.has_messages;
      if (messages) {
        const uint32_t core_j = visit.layer - cfg.loop.core_start;
        void* qm_j = off(cross_qm, static_cast<size_t>(2u * core_j) * H * 4u);
        void* kv_j = off(cross_kv, static_cast<size_t>(2u * core_j) * H * 4u);
        if (!K.loop_messages.launch(D2(rows, 4), D1(256), err, d_bank0, d_bank1, qm_j, kv_j,
                                    d_messages, I(rows), I(H), eps))
          return false;
      }

      const uint32_t nq = lp.is_global ? 3u : 1u;
      void* aq = attn_queries[visit.layer];
      if (messages) {
        const bool once = (nq == 1u);
        void* ar_out = once ? d_raw : d_raw;  // always FP32 into d_raw[0..nq-1]
        if (!K.loop_ar.launch(D1(rows), D1(256), err, d_blocks_ptrs, partial, I(1), aq, ar_out,
                              I(n_blocks), I(nq), I(rows), I(H), eps))
          return false;
        // Gate all 3 roles (q, k, v): when once==true, roles 1 & 2 also read d_raw[0] as h!
        // Copy d_raw[0] to d_raw[1], d_raw[2] if once so in-place out[r] doesn't clobber h[0]!
        if (once) {
          if (!dev.copy(off(d_raw, raw_stride), d_raw, raw_stride, err) ||
              !dev.copy(off(d_raw, 2u * raw_stride), d_raw, raw_stride, err))
            return false;
        }
        for (uint32_t r = 0; r < 3u; ++r) {
          const ControllerW& ctl = lw.controllers[r];
          void* st_ptr = off(d_raw, r * raw_stride);
          void* m_ptr = off(d_messages, r * raw_stride);
          void* z_ptr = off(d_zeta, r * static_cast<size_t>(rows) * kLoopRank * 2u);
          if (!K.loop_gate_down.launch(D2(rows, 32), D1(256), err, st_ptr, m_ptr, ctl.down, z_ptr,
                                       I(H), eps))
            return false;
          if (!K.loop_gate_up.launch(D2(rows, cdiv(H, 64)), D1(64), err, st_ptr, m_ptr, z_ptr,
                                     ctl.forget, ctl.gain, st_ptr, I(H)))
            return false;
          void* nrm = lw.norms[r];
          if (!K.mix_blocks.launch(D1(rows), D1(256), err, d_blocks_ptrs, st_ptr, I(0), output_query,
                                   I(0), nrm, nrm, nrm, off(d_normed, r * norm_stride), I(0), I(1),
                                   I(rows), I(H), eps))
            return false;
        }
      } else {
        void* q_ptr = aq ? aq : output_query;
        if (!K.mix_blocks.launch(D1(rows), D1(256), err, d_blocks_ptrs, partial, I(1), q_ptr,
                                 I(aq ? 1 : 0), lw.norms[0], lw.norms[1], lw.norms[2], d_normed,
                                 I(n_blocks), I(nq), I(rows), I(H), eps))
          return false;
      }

      void* u_q = d_normed;
      void* u_k = (lp.is_global || messages) ? off(d_normed, norm_stride) : u_q;
      void* u_v = (lp.is_global || messages) ? off(d_normed, 2u * norm_stride) : u_q;

      if (!gemm_bf16(u_q, lw.wq, d_q_raw, rows, q_w, H, true, err) ||
          !gemm_bf16(u_k, lw.wk, d_k_raw, rows, kv_w, H, true, err) ||
          !gemm_bf16(u_v, lw.wv, d_v_raw, rows, kv_w, H, true, err) ||
          !gemm_bf16(u_q, lw.wr, d_rel_raw, rows, rel_w, H, true, err) ||
          !gemm_bf16(u_q, lw.gate, d_gate, rows, q_w, H, true, err) ||
          !gemm_bf16(u_q, lw.sink, d_sink, rows, QH, H, true, err))
        return false;

      if (lp.is_global) {
        const long long n_dyn = static_cast<long long>(rows) * taps_w;
        if (!gemm_bf16(u_k, lw.k_dyn, d_k_dyn, rows, taps_w, H, false, err) ||
            !K.round_bf16.launch(D1(cdiv(n_dyn, 256)), D1(256), err, d_k_dyn, L(n_dyn)) ||
            !gemm_bf16(u_v, lw.v_dyn, d_v_dyn, rows, taps_w, H, false, err) ||
            !K.round_bf16.launch(D1(cdiv(n_dyn, 256)), D1(256), err, d_v_dyn, L(n_dyn)))
          return false;
      }

      void* dyn_k = lp.is_global ? d_k_dyn : d_t;
      void* dyn_v = lp.is_global ? d_v_dyn : d_t;
      if (!K.conv.launch(D1(cdiv(kv_w, 128)), D1(128), err, d_k_raw, vs.conv_k, lw.k_conv, dyn_k,
                         I(lp.is_global ? 1 : 0), partial, I(0), d_t, d_k_conv, I(KVH), I(kv_w),
                         I(rows), I(0)) ||
          !K.conv.launch(D1(cdiv(kv_w, 128)), D1(128), err, d_v_raw, vs.conv_v, lw.v_conv, dyn_v,
                         I(lp.is_global ? 1 : 0), partial, I(0), d_t, d_v_conv, I(KVH), I(kv_w),
                         I(rows), I(0)))
        return false;

      if (!K.attn_prep_dp.launch(D2(QH + 2u * KVH, rows), D1(128), err, d_q_raw, d_k_conv, d_v_conv,
                                 d_rel_raw, lw.q_scale, lw.rel_scale, d_pos, d_q_prep, d_rel_prep,
                                 vs.kc, vs.vc, I(QH), I(KVH), I(vs.ring), I(lp.is_global ? 1 : 0),
                                 cfg.qk_l2_clip_threshold, cfg.rel_l2_clip_threshold,
                                 static_cast<float>(cfg.log_scaling_n_floor), cfg.log_scaling_alpha,
                                 eps))
        return false;
      if (!K.rel_table.launch(D1(rows * QH), D1(256), err, d_rel_prep, lw.rel_proj, d_rel_tab))
        return false;
      const uint32_t win = lp.is_global ? 0u : cfg.sliding_window_size;
      if (!K.attend_dp.launch(D2(QH, rows), D1(128), err, d_q_prep, vs.kc, vs.vc, d_rel_tab, d_sink,
                              d_gate, d_pos, d_attn_heads, I(QH), I(KVH), I(vs.ring), I(win)))
        return false;
      if (!gemm_bf16(d_attn_heads, lw.wo, d_attn_out, rows, H, q_w, true, err)) return false;

      if (lp.boundary) {
        if (!dev.copy(d_blocks[n_blocks], partial, static_cast<size_t>(rows) * H * 2u, err))
          return false;
        ++n_blocks;
      }

      if (!K.conv.launch(D1(cdiv(H, 128)), D1(128), err, d_attn_out, vs.conv_attn, lw.attn_conv, d_t,
                         I(0), partial, I(lp.boundary ? 0 : 1), d_t, d_attn_out, I(1), I(H), I(rows),
                         I(1)))
        return false;

      void* mq = mlp_queries[visit.layer];
      if (messages) {
        if (!K.loop_ar.launch(D1(rows), D1(256), err, d_blocks_ptrs, d_t, I(0), mq, d_raw,
                              I(n_blocks), I(1), I(rows), I(H), eps))
          return false;
        const ControllerW& ctl = lw.controllers[3];
        void* m_ptr = off(d_messages, 3u * raw_stride);
        if (!K.loop_gate_down.launch(D2(rows, 32), D1(256), err, d_raw, m_ptr, ctl.down, d_zeta,
                                     I(H), eps) ||
            !K.loop_gate_up.launch(D2(rows, cdiv(H, 64)), D1(64), err, d_raw, m_ptr, d_zeta,
                                   ctl.forget, ctl.gain, d_raw, I(H)) ||
            !K.mix_blocks.launch(D1(rows), D1(256), err, d_blocks_ptrs, d_raw, I(0), output_query,
                                 I(0), lw.mlp_norm, lw.mlp_norm, lw.mlp_norm, d_normed, I(0), I(1),
                                 I(rows), I(H), eps))
          return false;
      } else {
        if (!K.mix_blocks.launch(D1(rows), D1(256), err, d_blocks_ptrs, d_t, I(0), mq, I(1),
                                 lw.mlp_norm, lw.mlp_norm, lw.mlp_norm, d_normed, I(n_blocks), I(1),
                                 I(rows), I(H), eps))
          return false;
      }

      const uint32_t E = cfg.n_routed_experts;
      const uint32_t Kexp = cfg.num_experts_per_tok;
      const uint32_t Inter = cfg.intermediate_size;
      if (!K.router_dot.launch(D2(cdiv(E, 8), rows), D1(128), err, d_normed, lw.router, d_route_scores,
                               I(E), I(H)) ||
          !K.topk.launch(D1(rows), D1(128), err, d_route_scores, lw.router_bias, d_route_pick,
                         d_route_wts, I(E), I(Kexp), cfg.route_scale))
        return false;
      const uint32_t slots = rows * Kexp;
      if (lw.is_mxfp8) {
        if (!K.moe_mxfp8_w13.launch(D2(cdiv(Inter, 16), slots), D1(128), err, d_normed, d_route_pick,
                                    lw.w13.codes, lw.w13.scales, d_moe_h, I(Kexp), I(H), I(Inter),
                                    I(E), cfg.mlp_gate_softcap, cfg.mlp_up_softcap) ||
            !K.moe_mxfp8_w2.launch(D2(cdiv(H, 32), slots), D1(128), err, d_moe_h, d_route_pick,
                                   lw.w2.codes, lw.w2.scales, d_moe_eo, I(Kexp), I(H), I(Inter),
                                   I(E)))
          return false;
      } else {
        if (!K.moe_w13.launch(D2(cdiv(Inter, 16), slots), D1(128), err, d_normed, d_route_pick,
                              lw.w13.codes, lw.w13.scales, lw.w13.amax, lw.w13.den, d_moe_h, I(Kexp),
                              I(H), I(Inter), I(E), cfg.mlp_gate_softcap, cfg.mlp_up_softcap) ||
            !K.moe_w2.launch(D2(cdiv(H, 32), slots), D1(128), err, d_moe_h, d_route_pick, lw.w2.codes,
                             lw.w2.scales, lw.w2.amax, lw.w2.den, d_moe_eo, I(Kexp), I(H), I(Inter),
                             I(E)))
          return false;
      }
      if (!K.moe_combine.launch(D2(cdiv(H, 128), rows), D1(128), err, d_route_pick, d_route_wts,
                                d_moe_eo, d_moe_out, I(rows), I(H), I(Kexp), I(E)))
        return false;

      if (!K.conv.launch(D1(cdiv(H, 128)), D1(128), err, d_moe_out, vs.conv_mlp, lw.mlp_conv, d_t,
                         I(0), partial, I(0), d_t, next, I(1), I(H), I(rows), I(2)))
        return false;
      std::swap(partial, next);

      if (cfg.is_loop()) {
        if (visit.layer + 1u == cfg.loop.core_start) {
          if (!dev.copy(d_prelude, partial, static_cast<size_t>(rows) * H * 2u, err)) return false;
        }
        if (visit.pass > 0u && visit.pass < cfg.loop.passes && visit.layer + 1u == cfg.loop.core_end) {
          if (!dev.copy(d_bank0, d_blocks[n_blocks - 1u], static_cast<size_t>(rows) * H * 2u, err) ||
              !dev.copy(d_bank1, partial, static_cast<size_t>(rows) * H * 2u, err))
            return false;
        }
      }
    }

    if (!compute_last_logits) return true;

    if (!K.mix_blocks.launch(D1(rows), D1(256), err, d_blocks_ptrs, partial, I(1), output_query,
                             I(1), norm, norm, norm, d_hidden, I(n_blocks), I(1), I(rows), I(H), eps))
      return false;
    void* last_h = off(d_hidden, static_cast<size_t>(rows - 1u) * H * 2u);
    const uint32_t V = cfg.unpadded_vocab_size;
    if (unembed_q8) {
      if (!K.gemv_w8a16_r1_f32.launch(D1(cdiv(V, 16)), D1(128), err, last_h, unembed_q8, unembed_sc,
                                      d_logits, I(V), I(H)))
        return false;
    } else {
      if (!gemm_bf16(last_h, unembed, d_logits, 1u, V, H, false, err)) return false;
    }
    if (!K.softcap_bf16.launch(D1(cdiv(V, 256)), D1(256), err, d_logits, L(V),
                               cfg.final_logit_softcapping))
      return false;
    return K.top1_f32.launch(D1(1), D1(512), err, d_logits, d_top1_id, I(V));
  }

  bool capture_decode_graph(std::string& err) {
    if (!dev.create_command_list(decode_cl, err)) return false;
    if (!dev.begin_capture(decode_cl, err)) return false;
    bool ok = dev.copy(d_ids, h_ids.ptr(), 4, err);
    if (ok) ok = enqueue_forward(1u, true, err);
    if (ok) ok = K.inc_pos.launch(D1(1), D1(1), err, d_pos, I(1));
    if (ok) ok = dev.copy(h_top1.ptr(), d_top1_id, 4, err);
    std::string e2;
    if (!dev.end_capture(decode_cl, e2) && ok) {
      err = e2;
      ok = false;
    }
    return ok;
  }

  bool sample_logits_host(const Inkling2GenerateParams& params, std::mt19937_64& rng,
                          int32_t& out_tok, std::string& err) {
    const uint32_t V = cfg.unpadded_vocab_size;
    if (!dev.copy(h_logits.ptr(), d_logits, static_cast<size_t>(V) * 4u, err) || !dev.synchronize(err))
      return false;
    const float* lg = h_logits.as<float>();
    const float inv_t = 1.0f / std::max(params.temperature, 1e-6f);
    float mx = -std::numeric_limits<float>::infinity();
    for (uint32_t i = 0; i < V; ++i)
      if (lg[i] > mx) mx = lg[i];
    std::vector<std::pair<float, int32_t>> items;
    items.reserve(256);
    double sum = 0.0;
    const float thresh = mx - 20.0f / inv_t;
    for (uint32_t i = 0; i < V; ++i) {
      if (lg[i] >= thresh) {
        const float p = std::exp((lg[i] - mx) * inv_t);
        items.push_back({p, static_cast<int32_t>(i)});
        sum += p;
      }
    }
    if (items.empty()) {
      out_tok = 0;
      return true;
    }
    std::sort(items.begin(), items.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    size_t keep = items.size();
    if (params.top_k > 0 && static_cast<size_t>(params.top_k) < keep) keep = static_cast<size_t>(params.top_k);
    double keep_sum = 0.0;
    const double cutoff = std::clamp<double>(params.top_p, 1e-4, 1.0) * sum;
    size_t k = 0;
    for (; k < keep; ++k) {
      keep_sum += items[k].first;
      if (keep_sum >= cutoff && k > 0) {
        ++k;
        break;
      }
    }
    if (k == 0) k = 1;
    std::uniform_real_distribution<double> dist(0.0, keep_sum);
    double r = dist(rng);
    out_tok = items[0].second;
    for (size_t i = 0; i < k; ++i) {
      r -= items[i].first;
      if (r <= 0.0) {
        out_tok = items[i].second;
        break;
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
  if (reasoning_effort <= 0.0) oss << "0";
  else oss << reasoning_effort;
  oss << "<|end_message|><|message_user|><|content_text|>" << user_prompt << "<|end_message|>";
  return oss.str();
}

bool Inkling2Engine::load(const Inkling2EngineOptions& opts, std::string& err) {
  unload();
  const auto t0 = Clock::now();
  impl_->opts = opts;
  if (opts.world != 1u) {
    err = "Inkling2 XPU engine currently supports world == 1";
    return false;
  }
  if (!load_inkling2_config(opts.model_dir, impl_->cfg, err)) return false;
  const Inkling2Config& cfg = impl_->cfg;
  if (!impl_->dev.open(err)) return false;
  const auto& di = impl_->dev.info();
  std::fprintf(stderr, "[xpu-ink2] %s (PCI 0x%04x): %u Xe-cores, %.1f GB VRAM, %u MHz\n",
               di.name.c_str(), di.device_id, di.xe_cores(), static_cast<double>(di.vram_bytes) / 1e9,
               di.core_clock_mhz);
  if (!impl_->load_kernels(err)) return false;

  SafetensorsStore st;
  if (!st.open(opts.model_dir, err)) return false;

  std::vector<ExpertPrecision> precs(cfg.num_hidden_layers, ExpertPrecision::Nvfp4);
  for (uint32_t i = 0; i < cfg.num_hidden_layers; ++i) {
    const TensorView* tv = st.find("model.llm.layers." + std::to_string(i) + ".mlp.experts.w13_weight");
    if (!tv) {
      err = "missing experts.w13_weight at layer " + std::to_string(i);
      return false;
    }
    if (tv->dtype == DType::U8) {
      precs[i] = ExpertPrecision::Nvfp4;
    } else if (tv->dtype == DType::F8_E4M3) {
      precs[i] = ExpertPrecision::Mxfp8;
    } else {
      err = "Inkling2 XPU requires ModelOpt NVFP4 (U8) or MXFP8 (F8_E4M3) experts at layer " + std::to_string(i);
      return false;
    }
  }
  impl_->plan = build_plan(cfg, precs);

  impl_->embed = impl_->put_tensor(st, "model.llm.embed.weight", DType::BF16, err);
  impl_->embed_norm = impl_->embed ? impl_->put_tensor(st, "model.llm.embed_norm.weight", DType::BF16, err) : nullptr;
  impl_->norm = impl_->embed_norm ? impl_->put_tensor(st, "model.llm.norm.weight", DType::BF16, err) : nullptr;
  impl_->output_query = impl_->norm ? impl_->put_tensor(st, "model.llm.attn_res.output_query", DType::F32, err) : nullptr;
  if (!impl_->output_query) return false;

  const bool use_q8_unembed =
      opts.q8_unembed ||
      (std::getenv("BLACKFOLD_XPU_Q8_UNEMBED") && std::atoi(std::getenv("BLACKFOLD_XPU_Q8_UNEMBED")) != 0);
  const TensorView* utv = st.find("model.llm.unembed.weight");
  if (!utv || utv->dtype != DType::BF16) {
    err = "missing BF16 model.llm.unembed.weight";
    return false;
  }
  if (use_q8_unembed) {
    const uint32_t V = cfg.unpadded_vocab_size;
    const uint32_t H = cfg.hidden_size;
    impl_->unembed_q8 = impl_->dalloc(static_cast<size_t>(V) * H, impl_->weight_bytes, err);
    impl_->unembed_sc = impl_->unembed_q8 ? impl_->dalloc(static_cast<size_t>(V) * 4u, impl_->weight_bytes, err) : nullptr;
    if (!impl_->unembed_sc) return false;
    const size_t row_b = static_cast<size_t>(H) * 2u;
    const uint32_t chunk_r = static_cast<uint32_t>(std::max<size_t>(1, (256u << 20) / row_b));
    Buffer scratch = impl_->dev.alloc_device(static_cast<size_t>(std::min(V, chunk_r)) * row_b, err);
    if (!scratch) return false;
    for (uint32_t r0 = 0; r0 < V; r0 += chunk_r) {
      const uint32_t rr = std::min(chunk_r, V - r0);
      if (!impl_->dev.upload(scratch.ptr(), utv->data + static_cast<size_t>(r0) * row_b, rr * row_b, err))
        return false;
      if (!impl_->K.quantize_w8a16.launch(D1(cdiv(rr, 8)), D1(128), err, scratch.ptr(),
                                          off(impl_->unembed_q8, static_cast<size_t>(r0) * H),
                                          off(impl_->unembed_sc, static_cast<size_t>(r0) * 4u), I(rr), I(H)))
        return false;
    }
    if (!impl_->dev.synchronize(err)) return false;
  } else {
    impl_->unembed = impl_->put_raw(utv->data, static_cast<size_t>(cfg.unpadded_vocab_size) * cfg.hidden_size * 2u, err);
    if (!impl_->unembed) return false;
  }

  if (cfg.is_loop()) {
    impl_->cross_qm = impl_->put_tensor(st, "model.llm.middle_cycle_cross_pass_queries", DType::F32, err);
    impl_->cross_kv = impl_->cross_qm ? impl_->put_tensor(st, "model.llm.middle_cycle_cross_pass_kv_queries", DType::F32, err) : nullptr;
    if (!impl_->cross_kv) return false;
  }

  impl_->attn_queries.assign(cfg.num_hidden_layers, nullptr);
  impl_->mlp_queries.assign(cfg.num_hidden_layers, nullptr);
  impl_->layers.assign(cfg.num_hidden_layers, LayerW{});
  for (uint32_t i = 0; i < cfg.num_hidden_layers; ++i) {
    const std::string li = std::to_string(i);
    const std::string lpfx = "model.llm.layers." + li + ".";
    const LayerPlan& lp = impl_->plan.layers[i];
    LayerW& lw = impl_->layers[i];
    impl_->mlp_queries[i] = impl_->put_tensor(st, "model.llm.attn_res.mlp_queries." + li, DType::F32, err);
    if (!impl_->mlp_queries[i]) return false;
    if (i > 0u) {
      impl_->attn_queries[i] = impl_->put_tensor(st, "model.llm.attn_res.attn_queries." + std::to_string(i - 1u), DType::F32, err);
      if (!impl_->attn_queries[i]) return false;
    }
    lw.wq = impl_->put_tensor(st, lpfx + "attn.wq_du.weight", DType::BF16, err);
    lw.wk = lw.wq ? impl_->put_tensor(st, lpfx + "attn.wk_dv.weight", DType::BF16, err) : nullptr;
    lw.wv = lw.wk ? impl_->put_tensor(st, lpfx + "attn.wv_dv.weight", DType::BF16, err) : nullptr;
    lw.wr = lw.wv ? impl_->put_tensor(st, lpfx + "attn.wr_du.weight", DType::BF16, err) : nullptr;
    lw.wo = lw.wr ? impl_->put_tensor(st, lpfx + "attn.wo_ud.weight", DType::BF16, err) : nullptr;
    lw.gate = lw.wo ? impl_->put_tensor(st, lpfx + "attn.gate_attn.weight", DType::BF16, err) : nullptr;
    lw.sink = lw.gate ? impl_->put_tensor(st, lpfx + "attn.attn_sink_proj.weight", DType::BF16, err) : nullptr;
    lw.q_scale = lw.sink ? impl_->put_tensor(st, lpfx + "attn.q_l2_clip.scale", DType::BF16, err) : nullptr;
    lw.rel_scale = lw.q_scale ? impl_->put_tensor(st, lpfx + "attn.rel_l2_clip.scale", DType::BF16, err) : nullptr;
    lw.rel_proj = lw.rel_scale ? impl_->put_tensor(st, lpfx + "attn.rel_logits_proj.proj", DType::BF16, err) : nullptr;
    if (!lw.rel_proj) return false;

    if (lp.is_global) {
      lw.k_conv = impl_->put_tensor(st, lpfx + "attn.k_sconv.static_w", DType::BF16, err);
      lw.v_conv = lw.k_conv ? impl_->put_tensor(st, lpfx + "attn.v_sconv.static_w", DType::BF16, err) : nullptr;
      lw.k_dyn = lw.v_conv ? impl_->put_tensor(st, lpfx + "attn.k_sconv.weight_proj", DType::BF16, err) : nullptr;
      lw.v_dyn = lw.k_dyn ? impl_->put_tensor(st, lpfx + "attn.v_sconv.weight_proj", DType::BF16, err) : nullptr;
      lw.norms[0] = lw.v_dyn ? impl_->put_tensor(st, lpfx + "q_input_norm.weight", DType::BF16, err) : nullptr;
      lw.norms[1] = lw.norms[0] ? impl_->put_tensor(st, lpfx + "k_input_norm.weight", DType::BF16, err) : nullptr;
      lw.norms[2] = lw.norms[1] ? impl_->put_tensor(st, lpfx + "v_input_norm.weight", DType::BF16, err) : nullptr;
      if (!lw.norms[2]) return false;
    } else {
      lw.k_conv = impl_->put_tensor(st, lpfx + "attn.k_sconv.weight", DType::BF16, err);
      lw.v_conv = lw.k_conv ? impl_->put_tensor(st, lpfx + "attn.v_sconv.weight", DType::BF16, err) : nullptr;
      lw.norms[0] = lw.v_conv ? impl_->put_tensor(st, lpfx + "attn_norm.weight", DType::BF16, err) : nullptr;
      if (!lw.norms[0]) return false;
      lw.norms[1] = lw.norms[2] = lw.norms[0];
    }

    lw.attn_conv = impl_->put_tensor(st, lpfx + "attn_sconv.weight", DType::BF16, err);
    lw.mlp_norm = lw.attn_conv ? impl_->put_tensor(st, lpfx + "mlp_norm.weight", DType::BF16, err) : nullptr;
    lw.mlp_conv = lw.mlp_norm ? impl_->put_tensor(st, lpfx + "mlp_sconv.weight", DType::BF16, err) : nullptr;
    lw.router = lw.mlp_conv ? impl_->put_tensor(st, lpfx + "mlp.gate.weight", DType::BF16, err) : nullptr;
    lw.router_bias = lw.router ? impl_->put_tensor(st, lpfx + "mlp.gate.bias", DType::F32, err) : nullptr;
    if (!lw.router_bias) return false;

    const std::string epfx = lpfx + "mlp.experts.";
    lw.is_mxfp8 = (precs[i] == ExpertPrecision::Mxfp8);
    if (lw.is_mxfp8) {
      lw.w13.codes = impl_->put_tensor(st, epfx + "w13_weight", DType::F8_E4M3, err);
      lw.w13.scales = lw.w13.codes ? impl_->put_tensor(st, epfx + "w13_weight_scale", DType::U8, err) : nullptr;
      lw.w2.codes = lw.w13.scales ? impl_->put_tensor(st, epfx + "w2_weight", DType::F8_E4M3, err) : nullptr;
      lw.w2.scales = lw.w2.codes ? impl_->put_tensor(st, epfx + "w2_weight_scale", DType::U8, err) : nullptr;
      if (!lw.w2.scales) return false;
    } else {
      lw.w13.codes = impl_->put_tensor(st, epfx + "w13_weight", DType::U8, err);
      lw.w13.scales = lw.w13.codes ? impl_->put_tensor(st, epfx + "w13_weight_scale", DType::F8_E4M3, err) : nullptr;
      lw.w13.amax = lw.w13.scales ? impl_->put_tensor(st, epfx + "w13_weight_amax", DType::F32, err) : nullptr;
      lw.w13.den = lw.w13.amax ? impl_->put_tensor(st, epfx + "w13_weight_outer_scale_denominator", DType::F32, err) : nullptr;
      lw.w2.codes = lw.w13.den ? impl_->put_tensor(st, epfx + "w2_weight", DType::U8, err) : nullptr;
      lw.w2.scales = lw.w2.codes ? impl_->put_tensor(st, epfx + "w2_weight_scale", DType::F8_E4M3, err) : nullptr;
      lw.w2.amax = lw.w2.scales ? impl_->put_tensor(st, epfx + "w2_weight_amax", DType::F32, err) : nullptr;
      lw.w2.den = lw.w2.amax ? impl_->put_tensor(st, epfx + "w2_weight_outer_scale_denominator", DType::F32, err) : nullptr;
      if (!lw.w2.den) return false;
    }

    if (cfg.is_loop() && i >= cfg.loop.core_start && i < cfg.loop.core_end) {
      const char* roles[4] = {"attn", "k", "v", "mlp"};
      for (int r = 0; r < 4; ++r) {
        const std::string cp = lpfx + "controllers." + roles[r] + ".";
        lw.controllers[r].down = impl_->put_tensor(st, cp + "down_weight", DType::BF16, err);
        lw.controllers[r].forget = lw.controllers[r].down ? impl_->put_tensor(st, cp + "forget_weight", DType::BF16, err) : nullptr;
        lw.controllers[r].gain = lw.controllers[r].forget ? impl_->put_tensor(st, cp + "gain_weight", DType::BF16, err) : nullptr;
        if (!lw.controllers[r].gain) return false;
      }
    }
    if ((i + 1u) % 6u == 0u) {
      std::fprintf(stderr, "[xpu-ink2] loaded %u/%u layers (%.2f GB VRAM)\n", i + 1u, cfg.num_hidden_layers,
                   static_cast<double>(impl_->weight_bytes) / 1e9);
    }
  }

  impl_->max_rows = std::clamp<uint32_t>(opts.max_prompt_rows > 0 ? opts.max_prompt_rows : 256u, 16u, 512u);
  const uint32_t H = cfg.hidden_size;
  const uint32_t QH = cfg.global_heads.q;
  const uint32_t KVH = cfg.global_heads.kv;
  const uint32_t q_w = QH * kHeadDim;
  const uint32_t kv_w = KVH * kHeadDim;
  const uint32_t rel_w = QH * cfg.d_rel;
  const uint32_t taps_w = KVH * kConvTaps;

  impl_->visits.assign(impl_->plan.visits.size(), VisitState{});
  const CacheLayout cl = build_cache_layout(cfg, impl_->plan, opts.max_ctx, impl_->max_rows, KVH);
  for (size_t vi = 0; vi < impl_->plan.visits.size(); ++vi) {
    VisitState& vs = impl_->visits[vi];
    vs.ring = cl.slots[vi].ring;
    const size_t kv_one = static_cast<size_t>(KVH) * vs.ring * kHeadDim * 2u;
    vs.conv_kv_bytes = static_cast<size_t>(3u) * kv_w * 4u;
    vs.conv_h_bytes = static_cast<size_t>(3u) * H * 4u;
    vs.kc = impl_->dalloc(kv_one, impl_->kv_bytes, err);
    vs.vc = vs.kc ? impl_->dalloc(kv_one, impl_->kv_bytes, err) : nullptr;
    vs.conv_k = vs.vc ? impl_->dalloc(vs.conv_kv_bytes, impl_->kv_bytes, err) : nullptr;
    vs.conv_v = vs.conv_k ? impl_->dalloc(vs.conv_kv_bytes, impl_->kv_bytes, err) : nullptr;
    vs.conv_attn = vs.conv_v ? impl_->dalloc(vs.conv_h_bytes, impl_->kv_bytes, err) : nullptr;
    vs.conv_mlp = vs.conv_attn ? impl_->dalloc(vs.conv_h_bytes, impl_->kv_bytes, err) : nullptr;
    if (!vs.conv_mlp) return false;
  }

  const size_t R = impl_->max_rows;
  uint64_t bptrs[kMaxBlocks];
  for (uint32_t b = 0; b < kMaxBlocks; ++b) {
    impl_->d_blocks[b] = impl_->dalloc(R * H * 2u, impl_->ws_bytes, err);
    if (!impl_->d_blocks[b]) return false;
    bptrs[b] = reinterpret_cast<uint64_t>(impl_->d_blocks[b]);
  }
  impl_->d_blocks_ptrs = impl_->dalloc(sizeof(bptrs), impl_->ws_bytes, err);
  if (!impl_->d_blocks_ptrs || !impl_->dev.upload(impl_->d_blocks_ptrs, bptrs, sizeof(bptrs), err))
    return false;

  struct WAlloc { void** p; size_t bytes; };
  const WAlloc wallocs[] = {
      {&impl_->d_ids, R * 4u},
      {&impl_->d_pos, 16u},
      {&impl_->d_top1_id, 16u},
      {&impl_->d_partial_a, R * H * 2u},
      {&impl_->d_partial_b, R * H * 2u},
      {&impl_->d_prelude, R * H * 2u},
      {&impl_->d_bank0, R * H * 2u},
      {&impl_->d_bank1, R * H * 2u},
      {&impl_->d_raw, 3u * R * H * 4u},
      {&impl_->d_zeta, 3u * R * kLoopRank * 2u},
      {&impl_->d_messages, 4u * R * H * 4u},
      {&impl_->d_normed, 3u * R * H * 2u},
      {&impl_->d_t, R * H * 4u},
      {&impl_->d_q_raw, R * q_w * 2u},
      {&impl_->d_k_raw, R * kv_w * 2u},
      {&impl_->d_v_raw, R * kv_w * 2u},
      {&impl_->d_rel_raw, R * rel_w * 2u},
      {&impl_->d_k_conv, R * kv_w * 2u},
      {&impl_->d_v_conv, R * kv_w * 2u},
      {&impl_->d_k_dyn, R * taps_w * 4u},
      {&impl_->d_v_dyn, R * taps_w * 4u},
      {&impl_->d_gate, R * q_w * 2u},
      {&impl_->d_sink, R * QH * 2u},
      {&impl_->d_q_prep, R * q_w * 2u},
      {&impl_->d_rel_prep, R * rel_w * 2u},
      {&impl_->d_rel_tab, R * QH * kRelExtent * 2u},
      {&impl_->d_attn_heads, R * q_w * 2u},
      {&impl_->d_attn_out, R * H * 2u},
      {&impl_->d_route_scores, R * cfg.n_routed_experts * 4u},
      {&impl_->d_route_pick, R * cfg.num_experts_per_tok * 4u},
      {&impl_->d_route_wts, R * cfg.num_experts_per_tok * 4u},
      {&impl_->d_moe_h, R * cfg.num_experts_per_tok * cfg.intermediate_size * 2u},
      {&impl_->d_moe_eo, R * cfg.num_experts_per_tok * H * 2u},
      {&impl_->d_moe_out, R * H * 2u},
      {&impl_->d_hidden, R * H * 2u},
      {&impl_->d_logits, static_cast<size_t>(cfg.unpadded_vocab_size) * 4u},
  };
  for (const WAlloc& wa : wallocs) {
    *wa.p = impl_->dalloc(wa.bytes, impl_->ws_bytes, err);
    if (!*wa.p) return false;
  }

  impl_->h_ids = impl_->dev.alloc_host(R * 4u, err);
  impl_->h_pos = impl_->h_ids ? impl_->dev.alloc_host(16u, err) : Buffer();
  impl_->h_top1 = impl_->h_pos ? impl_->dev.alloc_host(16u, err) : Buffer();
  impl_->h_logits = impl_->h_top1 ? impl_->dev.alloc_host(static_cast<size_t>(cfg.unpadded_vocab_size) * 4u, err) : Buffer();
  if (!impl_->h_logits) return false;

  if (!impl_->reset_state(err)) return false;

  if (opts.use_graphs &&
      !(std::getenv("BLACKFOLD_XPU_NO_GRAPH") && std::atoi(std::getenv("BLACKFOLD_XPU_NO_GRAPH")) != 0)) {
    std::string gerr;
    if (impl_->capture_decode_graph(gerr)) {
      impl_->graph_ready = true;
    } else {
      std::fprintf(stderr, "[xpu-ink2] warning: graph capture skipped (%s)\n", gerr.c_str());
    }
  }

  impl_->loaded = true;
  std::fprintf(stderr,
               "[xpu-ink2] loaded %s (layers=%u, visits=%zu, weights=%.2f GB, kv=%.2f GB, ws=%.2f GB, graph=%d, q8_unembed=%d) in %.2f s\n",
               cfg.model_type.c_str(), cfg.num_hidden_layers, impl_->plan.visits.size(),
               static_cast<double>(impl_->weight_bytes) / 1e9,
               static_cast<double>(impl_->kv_bytes) / 1e9,
               static_cast<double>(impl_->ws_bytes) / 1e9, impl_->graph_ready ? 1 : 0,
               impl_->unembed_q8 ? 1 : 0, elapsed_ms(t0) / 1000.0);
  return true;
}

void Inkling2Engine::unload() {
  if (!impl_) return;
  std::string e;
  if (impl_->dev.is_open()) impl_->dev.synchronize(e);
  impl_->decode_cl = xpu::CommandList{};
  impl_->graph_ready = false;
  impl_->pool.clear();
  impl_->h_ids.reset();
  impl_->h_pos.reset();
  impl_->h_top1.reset();
  impl_->h_logits.reset();
  impl_->loaded = false;
}

const Inkling2Config& Inkling2Engine::config() const { return impl_->cfg; }
uint32_t Inkling2Engine::rank() const { return 0; }
uint32_t Inkling2Engine::world() const { return 1; }
bool Inkling2Engine::is_loaded() const { return impl_ && impl_->loaded; }
bool Inkling2Engine::has_vision() const { return false; }

bool Inkling2Engine::encode_image(const uint8_t* /*data*/, size_t /*len*/, EncodedInkling2Image& /*out*/,
                                  std::string& err) {
  err = "Inkling2 vision encoder is not yet supported on XPU";
  return false;
}

bool Inkling2Engine::generate(const std::vector<int32_t>& prompt_ids, const Inkling2GenerateParams& params,
                              std::vector<int32_t>& out_tokens, Inkling2GenerateStats& stats,
                              const TokenCallback& on_token, std::string& err, const TickCallback& on_tick) {
  out_tokens.clear();
  stats = Inkling2GenerateStats{};
  if (!impl_->loaded) {
    err = "Inkling2 XPU engine not loaded";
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
  if (!impl_->reset_state(err)) return false;

  const auto t_total = Clock::now();
  const auto t_pf = Clock::now();
  const size_t n_prompt = prompt_ids.size();
  for (size_t off_p = 0; off_p < n_prompt; off_p += impl_->max_rows) {
    const uint32_t rows = static_cast<uint32_t>(std::min<size_t>(impl_->max_rows, n_prompt - off_p));
    const bool last = (off_p + rows == n_prompt);
    std::memcpy(impl_->h_ids.ptr(), prompt_ids.data() + off_p, static_cast<size_t>(rows) * 4u);
    *impl_->h_pos.as<int32_t>() = static_cast<int32_t>(impl_->cur_pos);
    if (!impl_->dev.copy(impl_->d_pos, impl_->h_pos.ptr(), 4, err) ||
        !impl_->dev.copy(impl_->d_ids, impl_->h_ids.ptr(), static_cast<size_t>(rows) * 4u, err) ||
        !impl_->enqueue_forward(rows, last, err))
      return false;
    impl_->cur_pos += rows;
    *impl_->h_pos.as<int32_t>() = static_cast<int32_t>(impl_->cur_pos);
    if (!impl_->dev.copy(impl_->d_pos, impl_->h_pos.ptr(), 4, err)) return false;
    if (last && params.temperature <= 0.0f) {
      if (!impl_->dev.copy(impl_->h_top1.ptr(), impl_->d_top1_id, 4, err)) return false;
    }
    if (!impl_->dev.synchronize(err)) return false;
    if (on_tick && !on_tick()) break;
  }
  stats.prefill_ms = elapsed_ms(t_pf);
  stats.prompt_tokens = n_prompt;

  if (params.max_tokens <= 0) {
    stats.total_ms = elapsed_ms(t_total);
    return true;
  }

  auto is_stop = [&](int32_t t) {
    if (t == static_cast<int32_t>(impl_->cfg.eos_token_id)) return true;
    for (int32_t s : params.stop_token_ids)
      if (t == s) return true;
    return false;
  };

  std::mt19937_64 rng(params.seed ? params.seed : 42ull);
  int32_t tok = 0;
  if (params.temperature <= 0.0f) {
    tok = *impl_->h_top1.as<int32_t>();
  } else {
    if (!impl_->sample_logits_host(params, rng, tok, err)) return false;
  }

  const auto t_dec = Clock::now();
  out_tokens.push_back(tok);
  if (is_stop(tok)) stats.hit_eos = true;
  bool keep = (!on_token || on_token(tok)) && !stats.hit_eos &&
              static_cast<int>(out_tokens.size()) < params.max_tokens;

  while (keep && impl_->cur_pos < impl_->opts.max_ctx) {
    *impl_->h_ids.as<int32_t>() = tok;
    if (params.temperature <= 0.0f && impl_->graph_ready) {
      if (!impl_->dev.execute(impl_->decode_cl, err)) return false;
      impl_->cur_pos += 1u;
      tok = *impl_->h_top1.as<int32_t>();
    } else {
      if (!impl_->dev.copy(impl_->d_ids, impl_->h_ids.ptr(), 4, err) ||
          !impl_->enqueue_forward(1u, true, err) ||
          !impl_->K.inc_pos.launch(D1(1), D1(1), err, impl_->d_pos, I(1)))
        return false;
      impl_->cur_pos += 1u;
      if (params.temperature <= 0.0f) {
        if (!impl_->dev.copy(impl_->h_top1.ptr(), impl_->d_top1_id, 4, err) || !impl_->dev.synchronize(err))
          return false;
        tok = *impl_->h_top1.as<int32_t>();
      } else {
        if (!impl_->sample_logits_host(params, rng, tok, err)) return false;
      }
    }
    out_tokens.push_back(tok);
    if (is_stop(tok)) stats.hit_eos = true;
    if (on_token && !on_token(tok)) break;
    if (stats.hit_eos || static_cast<int>(out_tokens.size()) >= params.max_tokens) break;
    if (on_tick && !on_tick()) break;
  }

  stats.decode_ms = elapsed_ms(t_dec);
  stats.generated_tokens = out_tokens.size();
  stats.total_ms = elapsed_ms(t_total);
  return true;
}

bool Inkling2Engine::generate_multimodal(const std::vector<int32_t>& prompt_ids,
                                         const std::vector<uint16_t>& vis_embeds_bf16,
                                         const Inkling2GenerateParams& params,
                                         std::vector<int32_t>& out_tokens, Inkling2GenerateStats& stats,
                                         const TokenCallback& on_token, std::string& err,
                                         const TickCallback& on_tick) {
  if (!vis_embeds_bf16.empty()) {
    err = "Inkling2 multimodal vision generation is not yet supported on XPU";
    return false;
  }
  return generate(prompt_ids, params, out_tokens, stats, on_token, err, on_tick);
}

bool Inkling2Engine::dump_prompt_hiddens(const std::vector<int32_t>&, std::vector<float>&,
                                         std::vector<float>&, std::vector<float>&, std::string& err) {
  err = "dump_prompt_hiddens is not yet implemented on XPU";
  return false;
}

bool Inkling2Engine::eval_teacher_forced_logits(const std::vector<int32_t>&, const std::vector<int32_t>&,
                                                const std::vector<std::vector<int32_t>>&,
                                                std::vector<float>&, std::vector<float>&,
                                                std::vector<std::vector<int32_t>>&,
                                                std::vector<std::vector<float>>&,
                                                std::vector<std::vector<float>>&, int, std::string& err) {
  err = "eval_teacher_forced_logits is not yet implemented on XPU";
  return false;
}

bool Inkling2Engine::run_follower_loop(std::string& err) {
  err = "multi-rank follower loop is not supported on XPU";
  return false;
}
void Inkling2Engine::send_shutdown() {}

int Inkling2Engine::max_batch_slots() const noexcept { return 1; }
uint32_t Inkling2Engine::slot_max_ctx() const noexcept { return impl_ ? impl_->opts.max_ctx : 0u; }
bool Inkling2Engine::begin_prefill_slot(int, const std::vector<int32_t>&, int&, std::string& err) {
  err = "multi-slot batching not enabled on XPU";
  return false;
}
bool Inkling2Engine::step_prefill_slot(int, const std::vector<int32_t>&, const Inkling2GenerateParams&,
                                       int&, bool&, int32_t&, std::string& err) {
  err = "multi-slot batching not enabled on XPU";
  return false;
}
bool Inkling2Engine::decode_batch_slots(const std::vector<int>&, const std::vector<int32_t>&,
                                        const std::vector<Inkling2GenerateParams>&, std::vector<int32_t>&,
                                        std::string& err) {
  err = "multi-slot batching not enabled on XPU";
  return false;
}
bool Inkling2Engine::supports_single_slot_spec() const noexcept { return false; }
bool Inkling2Engine::decode_single_slot_spec(int, int32_t, const Inkling2GenerateParams&, int, int32_t,
                                             int32_t, std::vector<int32_t>&, std::string& err) {
  err = "single-slot spec not enabled on XPU";
  return false;
}
void Inkling2Engine::release_slot(int) {}

}  // namespace bf::inkling2
