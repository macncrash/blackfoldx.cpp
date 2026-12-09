// bf::Qwen4Engine on Intel Arc Pro B-series (Battlemage Xe2) through Level Zero + qwen4_bmg.cl.
//
// Drop-in replacement for src/engine/qwen4_engine.cu (same class / header).  Memory placement:
//   * core weights (embed, lm_head, HC, GDN / QSA mixers, routers, shared experts, routed NVFP4
//     experts, online-W8A16 dense) -> device VRAM (zeMemAllocDevice)
//   * the 128 PLE n-gram shards (~11.5 GB) -> pinned HOST USM (zeMemAllocHost) when the card has
//     < 40 GiB of VRAM (Arc Pro B65 = 32 GB); the GPU reads 16 rows x 128 dims per token over PCIe
//   * GDN state, conv tails and the QSA KV cache -> device VRAM
// Decode is host-synchronous (one token per submit, argmax read back); no graphs, no speculation
// (a configured drafter is ignored with a warning).
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "blackfold/qwen4_engine.hpp"
#include "blackfold/safetensors.hpp"
#include "blackfold/xpu_runtime.hpp"

namespace bf {
namespace {

using xpu::Buffer;
using xpu::Dim3;
using xpu::Kernel;
namespace geom = xpu::geom;

using Clock = std::chrono::steady_clock;
double elapsed_ms(Clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

constexpr uint64_t kGiB = 1ull << 30;
constexpr uint64_t kPleHostThreshold = 40 * kGiB;  // VRAM below this -> PLE shards in host USM

inline int32_t I(long long v) { return static_cast<int32_t>(v); }
inline int64_t L(long long v) { return static_cast<int64_t>(v); }
inline uint32_t ceil_div(long long a, long long b) { return static_cast<uint32_t>((a + b - 1) / b); }
inline Dim3 D1(uint32_t x) { return Dim3{x, 1, 1}; }
inline Dim3 D2(uint32_t x, uint32_t y) { return Dim3{x, y, 1}; }
inline void* off(void* p, size_t bytes) { return static_cast<char*>(p) + bytes; }

float bf16_to_f32(uint16_t b) {
  const uint32_t u = static_cast<uint32_t>(b) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

// One linear weight [n, k] in any of the four formats.
struct XW {
  enum Fmt { BF16 = 0, MXFP8 = 1, NVFP4 = 2, W8A16 = 3 } fmt = BF16;
  void* w = nullptr;
  void* s = nullptr;   // MXFP8 / NVFP4 block scales
  void* rs = nullptr;  // W8A16 per-row FP32 scale
  float gs = 1.0f;     // NVFP4 global scale
  int n = 0, k = 0;
};
struct HcW {
  void* norm = nullptr;
  XW down, up, inject;
  bool has_inject = false;
};
struct GdnW {
  XW qkv, z, a, b, out;
  void *conv = nullptr, *norm = nullptr, *a_log = nullptr, *dt_bias = nullptr;
  int flags = 0;
};
struct QsaW {
  XW q, k, v, o, idx;
  void *qn = nullptr, *kn = nullptr, *iqn = nullptr, *ikn = nullptr;
};
struct PleW {
  bool present = false;
  XW key, val;
  void *nk = nullptr, *nq = nullptr, *nc = nullptr, *conv = nullptr;
  void *shard_w = nullptr, *shard_s = nullptr, *shard_gs = nullptr;  // device arrays of (host or device) pointers
  void *mult = nullptr, *offs = nullptr, *vsz = nullptr, *order = nullptr;
  int heads = 16, head_dim = 128, max_n = 3, n_shards = 128;
  int64_t rows_per_shard = 0;
};
struct ExpertT {
  void *gw = nullptr, *gsc = nullptr, *ggs = nullptr, *uw = nullptr, *usc = nullptr, *ugs = nullptr, *dw = nullptr,
       *dsc = nullptr, *dgs = nullptr;
  int E = 0;
};
struct LayerW {
  bool is_qsa = false;
  HcW attn_hc, mlp_hc;
  GdnW gdn;
  QsaW qsa;
  PleW ple;
  XW router, sh_gate, sh_up, sh_down, sh_egate;
  ExpertT ex;
};

struct Kernels {
  Kernel gemv_bf16, gemv_w8a16, gemv_mxfp8, gemv_nvfp4, quantize, embed, hc_norm, hc_act, hc_mix, hc_wb, gdn, gdn_tail,
      qsa_prep, qsa_score, qsa_select, qsa_step, ple_gather, ple_gate, ple_mix, ple_tail, route, moe_gu, moe_down,
      dense_act, moe_mix, argmax;
};

void parallel_for(int threads, size_t n, const std::function<void(size_t)>& fn) {
  threads = std::max(1, std::min<int>(threads, static_cast<int>(n)));
  std::atomic<size_t> next{0};
  std::vector<std::thread> pool;
  for (int t = 0; t < threads; ++t)
    pool.emplace_back([&] {
      for (size_t i; (i = next.fetch_add(1)) < n;) fn(i);
    });
  for (auto& th : pool) th.join();
}

}  // namespace

struct Qwen4Engine::Impl {
  xpu::Device dev;
  xpu::Module mod;
  Kernels K;
  SafetensorsStore store;
  RuntimeModelConfig cfg;
  Qwen4EngineOptions opts;
  Qwen4Stats stats;

  std::vector<Buffer> pool;  // every weight / state / workspace allocation
  uint64_t vram_weight_bytes = 0, host_usm_bytes = 0;
  bool ple_host = false;

  void* embed_w = nullptr;
  XW lm_head;
  HcW readout_hc;
  std::vector<LayerW> layers;

  struct GdnS { void *conv_tail = nullptr, *state = nullptr; size_t conv_bytes = 0, state_bytes = 0; };
  struct QsaS { void *k = nullptr, *v = nullptr, *ik = nullptr; };
  std::vector<GdnS> gdn_s;
  std::vector<QsaS> qsa_s;
  void* ple_tail_buf = nullptr;
  size_t ple_tail_bytes = 0;
  int32_t ple_hist[2] = {0, 0};
  int ple_layer = -1;
  int top_k = 8;
  int pos = 0;
  int R = 64;  // max rows per forward

  // activations / workspaces (device)
  void *d_tokens = nullptr, *d_ngram = nullptr, *d_h = nullptr, *d_normed = nullptr, *d_hc_down = nullptr,
       *d_hc_low = nullptr, *d_hc_up = nullptr, *d_inj_raw = nullptr, *d_inj = nullptr, *d_mixed = nullptr,
       *d_branch = nullptr, *d_qkv = nullptr, *d_z = nullptr, *d_a = nullptr, *d_b = nullptr, *d_knew = nullptr,
       *d_vnew = nullptr, *d_idxqk = nullptr, *d_router = nullptr, *d_picks = nullptr, *d_rw = nullptr,
       *d_logits = nullptr, *d_argmax = nullptr;
  void *w_qn = nullptr, *w_iq = nullptr, *w_scores = nullptr, *w_sel = nullptr, *w_cnt = nullptr, *w_probs = nullptr;
  void *w_emb = nullptr, *w_keys = nullptr, *w_vals = nullptr, *w_gated = nullptr, *w_pss = nullptr, *w_nrow = nullptr;
  void *w_h = nullptr, *w_eo = nullptr, *w_sg = nullptr, *w_su = nullptr, *w_sa = nullptr, *w_so = nullptr,
       *w_sgate = nullptr;
  Buffer h_tok_in, h_ngram, h_tok_out;  // pinned host staging for tokens

  // geometry
  int D = 0, S = 0, W = 0, LR = 0, V = 0, NK = 0, NV = 0, C_gdn = 0, E = 0, MI = 0, SI = 0, QH = 0, QKV = 0, QD = 0,
      IH = 0, ID = 0, ROT = 0, BUDGET = 0, CR = 0, MAXBLK = 1, MAXATT = 0;
  float eps = 1e-6f, theta = 1e7f;

  ~Impl() {
    std::string e;
    if (dev.is_open()) dev.synchronize(e);
  }

  // ---------------------------------------------------------------------------------------------
  // allocation + upload
  // ---------------------------------------------------------------------------------------------
  void* dalloc(size_t bytes, std::string& err) {
    Buffer b = dev.alloc_device(bytes, err);
    if (!b) return nullptr;
    void* p = b.ptr();
    vram_weight_bytes += b.bytes();
    pool.push_back(std::move(b));
    return p;
  }
  void* dalloc_zero(size_t bytes, std::string& err) {
    void* p = dalloc(bytes, err);
    if (p && !dev.fill(p, 0, bytes, err)) return nullptr;
    return p;
  }
  void* put(const void* src, size_t bytes, std::string& err) {
    void* p = dalloc(bytes, err);
    if (!p) return nullptr;
    if (bytes && !dev.upload(p, src, bytes, err)) return nullptr;
    return p;
  }
  void* put_f32(const TensorView* tv, bool add_one, std::string& err) {
    size_t count = 1;
    for (int64_t d : tv->shape) count *= static_cast<size_t>(d);
    std::vector<float> tmp(count);
    if (tv->dtype == DType::F32) {
      std::memcpy(tmp.data(), tv->data, count * 4);
      if (add_one)
        for (float& v : tmp) v += 1.0f;
    } else if (tv->dtype == DType::BF16) {
      const auto* s = reinterpret_cast<const uint16_t*>(tv->data);
      for (size_t i = 0; i < count; ++i) tmp[i] = bf16_to_f32(s[i]) + (add_one ? 1.0f : 0.0f);
    } else {
      err = "unsupported dtype for f32 conversion: " + tv->name;
      return nullptr;
    }
    return put(tmp.data(), count * 4, err);
  }
  void* put_tensor(const std::string& key, std::string& err, const TensorView** out = nullptr) {
    const TensorView* tv = store.find(key);
    if (!tv) {
      err = "missing tensor: " + key;
      return nullptr;
    }
    if (out) *out = tv;
    return put(tv->data, tv->nbytes, err);
  }
  void* put_f32_tensor(const std::string& key, bool add_one, std::string& err) {
    const TensorView* tv = store.find(key);
    if (!tv) {
      err = "missing tensor: " + key;
      return nullptr;
    }
    return put_f32(tv, add_one, err);
  }

  static bool dims_ok(XW::Fmt f, int k) {
    const int need = (f == XW::NVFP4 || f == XW::MXFP8) ? 32 : (f == XW::W8A16 ? 16 : 8);
    return k > 0 && k % need == 0;
  }

  bool stage_linear(const std::string& prefix, XW& out, bool allow_w8a16, std::string& err) {
    const TensorView* w = store.find(prefix + ".weight");
    if (!w) {
      err = "missing weight: " + prefix + ".weight";
      return false;
    }
    if (w->shape.size() != 2) {
      err = "weight is not 2-D: " + prefix;
      return false;
    }
    out = XW{};
    out.n = static_cast<int>(w->shape[0]);
    if (w->dtype == DType::BF16) {
      out.k = static_cast<int>(w->shape[1]);
      if (allow_w8a16 && opts.quantize_w8a16 && out.n >= 64 && out.k >= 256) {
        out.fmt = XW::W8A16;
        if (!dims_ok(out.fmt, out.k)) return err = "bad K for W8A16: " + prefix, false;
        out.w = dalloc(static_cast<size_t>(out.n) * out.k, err);
        out.rs = dalloc(static_cast<size_t>(out.n) * 4, err);
        if (!out.w || !out.rs) return false;
        // BF16 -> device scratch (<= ~256 MiB at a time) -> q4_quantize_w8a16
        const size_t row_bytes = static_cast<size_t>(out.k) * 2;
        const int chunk_rows = static_cast<int>(std::max<size_t>(1, (256u << 20) / row_bytes));
        const size_t scratch_bytes = static_cast<size_t>(std::min(out.n, chunk_rows)) * row_bytes;
        if (!quant_scratch || scratch_bytes > quant_scratch_bytes) {
          if (!dev.synchronize(err)) return false;
          quant_buf = dev.alloc_device(scratch_bytes, err);
          if (!quant_buf) return false;
          quant_scratch = quant_buf.ptr();
          quant_scratch_bytes = scratch_bytes;
        }
        for (int r0 = 0; r0 < out.n; r0 += chunk_rows) {
          const int rr = std::min(chunk_rows, out.n - r0);
          if (!dev.upload(quant_scratch, w->data + static_cast<size_t>(r0) * row_bytes, rr * row_bytes, err)) return false;
          if (!K.quantize.launch(D1(ceil_div(rr, 8)), D1(geom::kQuantWg), err, quant_scratch,
                                 off(out.w, static_cast<size_t>(r0) * out.k), off(out.rs, static_cast<size_t>(r0) * 4),
                                 I(rr), I(out.k)))
            return false;
        }
        return true;  // the next upload into the scratch is ordered after this kernel (in-order list)
      }
      out.fmt = XW::BF16;
      if (!dims_ok(out.fmt, out.k)) return err = "bad K for BF16: " + prefix, false;
      out.w = put(w->data, w->nbytes, err);
      return out.w != nullptr;
    }
    if (w->dtype == DType::F8_E4M3) {
      const TensorView* s = store.find(prefix + ".weight_scale");
      if (!s || s->dtype != DType::U8) return err = "missing MXFP8 U8 weight_scale for " + prefix, false;
      out.fmt = XW::MXFP8;
      out.k = static_cast<int>(w->shape[1]);
      if (!dims_ok(out.fmt, out.k)) return err = "bad K for MXFP8: " + prefix, false;
      out.w = put(w->data, w->nbytes, err);
      out.s = out.w ? put(s->data, s->nbytes, err) : nullptr;
      return out.s != nullptr;
    }
    if (w->dtype == DType::U8) {
      const TensorView* s = store.find(prefix + ".weight_scale");
      const TensorView* s2 = store.find(prefix + ".weight_scale_2");
      if (!s || s->dtype != DType::F8_E4M3 || !s2 || s2->dtype != DType::F32)
        return err = "missing NVFP4 weight_scale / weight_scale_2 for " + prefix, false;
      out.fmt = XW::NVFP4;
      out.k = static_cast<int>(w->shape[1]) * 2;
      if (!dims_ok(out.fmt, out.k)) return err = "bad K for NVFP4: " + prefix, false;
      std::memcpy(&out.gs, s2->data, 4);
      out.w = put(w->data, w->nbytes, err);
      out.s = out.w ? put(s->data, s->nbytes, err) : nullptr;
      return out.s != nullptr;
    }
    err = "unsupported weight dtype for " + prefix;
    return false;
  }
  Buffer quant_buf;
  void* quant_scratch = nullptr;
  size_t quant_scratch_bytes = 0;

  bool stage_hc(const std::string& prefix, bool has_inject, HcW& hc, std::string& err) {
    hc.norm = put_tensor(prefix + ".hc_norm.weight", err);
    if (!hc.norm) return false;
    if (!stage_linear(prefix + ".input_mix_weight_down", hc.down, true, err)) return false;
    if (!stage_linear(prefix + ".input_mix_weight_up", hc.up, true, err)) return false;
    hc.has_inject = has_inject;
    if (has_inject && !stage_linear(prefix + ".block_inject_weight", hc.inject, false, err)) return false;
    return true;
  }

  // 256 routed NVFP4 experts of one layer: concatenated device blobs + device pointer tables.
  bool stage_experts(const std::string& lpre, ExpertT& ex, Buffer& host_w, Buffer& host_s, std::string& err) {
    const char* projs[3] = {"gate_proj", "up_proj", "down_proj"};
    ex.E = E;
    void** tabs_w[3] = {&ex.gw, &ex.uw, &ex.dw};
    void** tabs_s[3] = {&ex.gsc, &ex.usc, &ex.dsc};
    void** tabs_g[3] = {&ex.ggs, &ex.ugs, &ex.dgs};
    for (int p = 0; p < 3; ++p) {
      std::vector<const TensorView*> wt(E), st(E);
      std::vector<float> gs(E);
      size_t total_w = 0, total_s = 0;
      for (int e = 0; e < E; ++e) {
        const std::string key = lpre + ".mlp.experts." + std::to_string(e) + "." + projs[p];
        wt[e] = store.find(key + ".weight");
        st[e] = store.find(key + ".weight_scale");
        const TensorView* s2 = store.find(key + ".weight_scale_2");
        if (!wt[e] || !st[e] || !s2) return err = "missing expert NVFP4 tensor: " + key, false;
        std::memcpy(&gs[e], s2->data, 4);
        total_w += wt[e]->nbytes;
        total_s += st[e]->nbytes;
      }
      void* dw = dalloc(total_w, err);
      void* ds = dalloc(total_s, err);
      if (!dw || !ds) return false;
      if (host_w.bytes() < total_w) {
        host_w = dev.alloc_host(total_w, err);
        if (!host_w) return false;
      }
      if (host_s.bytes() < total_s) {
        host_s = dev.alloc_host(total_s, err);
        if (!host_s) return false;
      }
      std::vector<uint64_t> pw(E), ps(E);
      size_t wo = 0, so = 0;
      std::vector<size_t> wofs(E), sofs(E);
      for (int e = 0; e < E; ++e) {
        wofs[e] = wo;
        sofs[e] = so;
        pw[e] = reinterpret_cast<uint64_t>(off(dw, wo));
        ps[e] = reinterpret_cast<uint64_t>(off(ds, so));
        wo += wt[e]->nbytes;
        so += st[e]->nbytes;
      }
      parallel_for(std::max(1, opts.upload_threads), static_cast<size_t>(E), [&](size_t e) {
        std::memcpy(static_cast<char*>(host_w.ptr()) + wofs[e], wt[e]->data, wt[e]->nbytes);
        std::memcpy(static_cast<char*>(host_s.ptr()) + sofs[e], st[e]->data, st[e]->nbytes);
      });
      if (!dev.copy(dw, host_w.ptr(), total_w, err) || !dev.copy(ds, host_s.ptr(), total_s, err) ||
          !dev.synchronize(err))  // host staging is reused for the next projection
        return false;
      *tabs_w[p] = put(pw.data(), pw.size() * 8, err);
      *tabs_s[p] = *tabs_w[p] ? put(ps.data(), ps.size() * 8, err) : nullptr;
      *tabs_g[p] = *tabs_s[p] ? put(gs.data(), gs.size() * 4, err) : nullptr;
      if (!*tabs_g[p]) return false;
    }
    return true;
  }

  bool stage_ple(const std::string& lpre, PleW& ple, std::string& err) {
    const std::string ppre = lpre + ".ple";
    if (!stage_linear(ppre + ".key_proj", ple.key, true, err)) return false;
    if (!stage_linear(ppre + ".value_proj", ple.val, true, err)) return false;
    ple.nk = put_f32_tensor(ppre + ".norm_key.weight", true, err);
    ple.nq = ple.nk ? put_f32_tensor(ppre + ".norm_query.weight", true, err) : nullptr;
    ple.nc = ple.nq ? put_f32_tensor(ppre + ".norm_conv.weight", true, err) : nullptr;
    ple.conv = ple.nc ? put_f32_tensor(ppre + ".conv1d.weight", false, err) : nullptr;
    if (!ple.conv) return false;

    const std::string epre = ppre + ".ple_embedding";
    const TensorView* mult = store.find(epre + ".layer_multipliers");
    const TensorView* offs = store.find(epre + ".ngram_heads_offsets");
    const TensorView* vszs = store.find(epre + ".ngram_heads_vocab_sizes");
    const TensorView* gs2 = store.find(epre + ".ngram_embedding.weight_scale_2");
    if (!mult || !offs || !vszs || !gs2) return err = "missing PLE metadata tensors under " + epre, false;
    const int n_shards = static_cast<int>(cfg.split_ngram_parts > 0 ? cfg.split_ngram_parts : 128);
    const int heads = static_cast<int>(offs->shape[0]);
    const int hpn = static_cast<int>(cfg.heads_per_ngram > 0 ? cfg.heads_per_ngram : 8);
    float global_scale = 1.0f;
    std::memcpy(&global_scale, gs2->data, 4);
    std::vector<float> shard_gs(n_shards, global_scale);
    std::vector<int32_t> head_order(heads);
    for (int h = 0; h < heads; ++h) head_order[h] = 2 + (h / hpn);

    std::vector<const TensorView*> tw(n_shards), ts(n_shards);
    size_t ple_bytes = 0;
    for (int s = 0; s < n_shards; ++s) {
      const std::string sp = epre + ".ngram_embedding.shard_" + std::to_string(s);
      tw[s] = store.find(sp + ".weight");
      ts[s] = store.find(sp + ".weight_scale");
      if (!tw[s] || !ts[s]) return err = "missing PLE shard " + sp, false;
      ple_bytes += tw[s]->nbytes + ts[s]->nbytes;
    }
    ple.rows_per_shard = tw[0]->shape[0];

    // Placement: BLACKFOLD_XPU_PLE=host|device|auto (auto: host USM when VRAM < 40 GiB).
    const char* mode = std::getenv("BLACKFOLD_XPU_PLE");
    const uint64_t vram = dev.info().vram_bytes;
    ple_host = vram == 0 || vram < kPleHostThreshold;
    if (mode && std::strcmp(mode, "host") == 0) ple_host = true;
    if (mode && std::strcmp(mode, "device") == 0) ple_host = false;
    std::fprintf(stderr, "[xpu] PLE: %d shards, %.2f GB -> %s (VRAM %.1f GB)\n", n_shards,
                 static_cast<double>(ple_bytes) / 1e9, ple_host ? "pinned host USM (zeMemAllocHost)" : "device VRAM",
                 static_cast<double>(vram) / 1e9);

    std::vector<uint64_t> pw(n_shards), ps(n_shards);
    if (ple_host) {
      std::vector<Buffer> bufs(2 * n_shards);
      for (int s = 0; s < n_shards; ++s) {
        bufs[2 * s] = dev.alloc_host(tw[s]->nbytes, err);
        bufs[2 * s + 1] = dev.alloc_host(ts[s]->nbytes, err);
        if (!bufs[2 * s] || !bufs[2 * s + 1]) return false;
      }
      parallel_for(std::max(1, opts.upload_threads), static_cast<size_t>(n_shards), [&](size_t s) {
        std::memcpy(bufs[2 * s].ptr(), tw[s]->data, tw[s]->nbytes);
        std::memcpy(bufs[2 * s + 1].ptr(), ts[s]->data, ts[s]->nbytes);
      });
      for (int s = 0; s < n_shards; ++s) {
        pw[s] = reinterpret_cast<uint64_t>(bufs[2 * s].ptr());
        ps[s] = reinterpret_cast<uint64_t>(bufs[2 * s + 1].ptr());
        host_usm_bytes += bufs[2 * s].bytes() + bufs[2 * s + 1].bytes();
      }
      for (auto& b : bufs) pool.push_back(std::move(b));
    } else {
      for (int s = 0; s < n_shards; ++s) {
        void* a = put(tw[s]->data, tw[s]->nbytes, err);
        void* b = a ? put(ts[s]->data, ts[s]->nbytes, err) : nullptr;
        if (!b) return false;
        pw[s] = reinterpret_cast<uint64_t>(a);
        ps[s] = reinterpret_cast<uint64_t>(b);
      }
    }
    ple.shard_w = put(pw.data(), n_shards * 8, err);
    ple.shard_s = ple.shard_w ? put(ps.data(), n_shards * 8, err) : nullptr;
    ple.shard_gs = ple.shard_s ? put(shard_gs.data(), n_shards * 4, err) : nullptr;
    ple.mult = ple.shard_gs ? put(mult->data, mult->nbytes, err) : nullptr;
    ple.offs = ple.mult ? put(offs->data, offs->nbytes, err) : nullptr;
    ple.vsz = ple.offs ? put(vszs->data, vszs->nbytes, err) : nullptr;
    ple.order = ple.vsz ? put(head_order.data(), heads * 4, err) : nullptr;
    if (!ple.order) return false;
    ple.heads = heads;
    ple.head_dim = 128;
    ple.max_n = static_cast<int>(mult->shape[0]);
    ple.n_shards = n_shards;
    ple.present = true;
    return true;
  }

  // ---------------------------------------------------------------------------------------------
  // load
  // ---------------------------------------------------------------------------------------------
  bool load_kernels(std::string& err) {
    const std::string src = xpu::locate_kernel_source("qwen4_bmg.cl");
    if (src.empty()) {
      err = "qwen4_bmg.cl not found (set BLACKFOLD_XPU_KERNELS=<dir containing it>)";
      return false;
    }
    if (!dev.load_module(src, xpu::kDefaultBuildOpts, mod, err)) return false;
    struct Item { Kernel* k; const char* name; };
    const Item items[] = {{&K.gemv_bf16, "q4_gemv_bf16"},     {&K.gemv_w8a16, "q4_gemv_w8a16"}, {&K.gemv_mxfp8, "q4_gemv_mxfp8"},
                          {&K.gemv_nvfp4, "q4_gemv_nvfp4"},   {&K.quantize, "q4_quantize_w8a16"}, {&K.embed, "q4_embed_lookup"},
                          {&K.hc_norm, "q4_hc_norm_streams"}, {&K.hc_act, "q4_hc_act"},         {&K.hc_mix, "q4_hc_mix_gated"},
                          {&K.hc_wb, "q4_hc_writeback"},      {&K.gdn, "q4_gdn_step"},          {&K.gdn_tail, "q4_gdn_conv_tail"},
                          {&K.qsa_prep, "q4_qsa_prep"},       {&K.qsa_score, "q4_qsa_score"},   {&K.qsa_select, "q4_qsa_select"},
                          {&K.qsa_step, "q4_qsa_step"},       {&K.ple_gather, "q4_ple_gather"}, {&K.ple_gate, "q4_ple_gate"},
                          {&K.ple_mix, "q4_ple_mix"},         {&K.ple_tail, "q4_ple_tail"},     {&K.route, "q4_moe_route"},
                          {&K.moe_gu, "q4_moe_nvfp4_gate_up"}, {&K.moe_down, "q4_moe_nvfp4_down"}, {&K.dense_act, "q4_dense_act"},
                          {&K.moe_mix, "q4_moe_mix"},         {&K.argmax, "q4_argmax_bf16"}};
    for (const Item& it : items)
      if (!mod.kernel(it.name, *it.k, err)) return false;
    for (const Item& it : items)
      if (it.k->spill_bytes() > 0)
        std::fprintf(stderr, "[xpu] note: %s spills %u B of registers\n", it.name, it.k->spill_bytes());
    return true;
  }

  bool load(const std::string& model_dir, const Qwen4EngineOptions& options, std::string& err) {
    const auto t0 = Clock::now();
    opts = options;
    if (!opts.drafter_dir.empty())
      std::fprintf(stderr, "[xpu] warning: DFlash2 speculative decoding is not implemented on XPU; serial W=1 decode\n");
    if (!dev.open(err)) return false;
    const auto& di = dev.info();
    std::fprintf(stderr, "[xpu] %s (PCI 0x%04x): %u Xe-cores, %.1f GB VRAM, %u MHz, max WG %u\n", di.name.c_str(), di.device_id,
                 di.xe_cores(), static_cast<double>(di.vram_bytes) / 1e9, di.core_clock_mhz, di.max_workgroup_size);
    if (di.max_workgroup_size && di.max_workgroup_size < static_cast<uint32_t>(geom::kGdnWg)) {
      err = "device max work-group size is below the 512 required by q4_gdn_step";
      return false;
    }
    if (!load_kernels(err)) return false;
    if (!store.open(model_dir, err)) return false;
    cfg = store.config();
    if (cfg.hidden_size <= 0 || cfg.num_hidden_layers <= 0) return err = "invalid config.json dimensions", false;
    top_k = opts.override_top_k > 0 ? opts.override_top_k : static_cast<int>(cfg.num_experts_per_tok > 0 ? cfg.num_experts_per_tok : 8);
    if (top_k < 1 || top_k > 8) return err = "top_k must be in 1..8", false;

    D = static_cast<int>(cfg.hidden_size);
    S = static_cast<int>(cfg.hc_count);
    W = D * S;
    LR = static_cast<int>(cfg.hc_lowrank);
    V = static_cast<int>(cfg.vocab_size);
    NK = static_cast<int>(cfg.linear_num_key_heads);
    NV = static_cast<int>(cfg.linear_num_value_heads);
    C_gdn = 2 * NK * 128 + NV * 128;
    E = static_cast<int>(cfg.num_experts);
    MI = static_cast<int>(cfg.moe_intermediate_size);
    SI = static_cast<int>(cfg.shared_expert_intermediate_size);
    QH = static_cast<int>(cfg.num_attention_heads);
    QKV = static_cast<int>(cfg.num_key_value_heads);
    QD = static_cast<int>(cfg.head_dim);
    ROT = static_cast<int>(std::llround(cfg.head_dim * cfg.partial_rotary_factor));
    theta = static_cast<float>(cfg.rope_theta > 0 ? cfg.rope_theta : 10000000.0);
    IH = static_cast<int>(cfg.indexer_n_heads);
    ID = static_cast<int>(cfg.indexer_head_dim);
    BUDGET = static_cast<int>(cfg.indexer_budget);
    CR = static_cast<int>(cfg.indexer_compress_ratio);
    eps = static_cast<float>(cfg.rms_norm_eps);
    R = std::max(1, opts.max_batch_rows);
    if (QD > 512 || ID > 256 || QD % 8) return err = "QSA head dims exceed the XPU kernel limits (head_dim <= 512, index dim <= 256)", false;
    if (BUDGET > 0 && (CR <= 0 || BUDGET % CR)) return err = "indexer budget must be a multiple of the compress ratio", false;
    if (NK <= 0 || NV % NK) return err = "invalid GDN head counts", false;
    MAXBLK = BUDGET > 0 ? (opts.max_ctx + CR - 1) / CR : 1;
    MAXATT = BUDGET > 0 ? BUDGET : opts.max_ctx;

    const std::string pre = "model.language_model.";
    embed_w = nullptr;
    {
      const TensorView* tv = store.find(pre + "embed_tokens.weight");
      if (!tv || tv->dtype != DType::BF16) return err = "missing / non-BF16 tensor: " + pre + "embed_tokens.weight", false;
      embed_w = put(tv->data, tv->nbytes, err);
      if (!embed_w) return false;
    }
    if (!stage_linear("lm_head", lm_head, true, err)) return false;
    if (!stage_hc(pre + "hyper_connection_mixer", false, readout_hc, err)) return false;

    const int Ln = static_cast<int>(cfg.num_hidden_layers);
    layers.assign(Ln, LayerW{});
    gdn_s.assign(Ln, GdnS{});
    qsa_s.assign(Ln, QsaS{});
    Buffer host_w, host_s;  // pinned staging for the expert blobs
    uint64_t kv_bytes = 0;
    for (int i = 0; i < Ln; ++i) {
      const std::string lpre = pre + "layers." + std::to_string(i);
      LayerW& lw = layers[i];
      lw.is_qsa = i < static_cast<int>(cfg.layer_types.size()) && cfg.layer_types[i] == "full_attention";
      if (!stage_hc(lpre + ".attn_hyper_connection", true, lw.attn_hc, err)) return false;
      if (!stage_hc(lpre + ".mlp_hyper_connection", true, lw.mlp_hc, err)) return false;
      if (lw.is_qsa) {
        const std::string sp = lpre + ".self_attn";
        QsaW& q = lw.qsa;
        if (!stage_linear(sp + ".q_proj", q.q, true, err) || !stage_linear(sp + ".k_proj", q.k, true, err) ||
            !stage_linear(sp + ".v_proj", q.v, true, err) || !stage_linear(sp + ".o_proj", q.o, true, err) ||
            !stage_linear(sp + ".indexer.index_qk_proj", q.idx, true, err))
          return false;
        q.qn = put_tensor(sp + ".q_norm.weight", err);
        q.kn = q.qn ? put_tensor(sp + ".k_norm.weight", err) : nullptr;
        q.iqn = q.kn ? put_tensor(sp + ".indexer.q_layernorm.weight", err) : nullptr;
        q.ikn = q.iqn ? put_tensor(sp + ".indexer.k_layernorm.weight", err) : nullptr;
        if (!q.ikn) return false;
        const size_t kvb = static_cast<size_t>(QKV) * opts.max_ctx * QD * 2;
        const size_t ikb = static_cast<size_t>(opts.max_ctx) * ID * 2;
        qsa_s[i].k = dalloc(kvb, err);
        qsa_s[i].v = qsa_s[i].k ? dalloc(kvb, err) : nullptr;
        qsa_s[i].ik = qsa_s[i].v ? dalloc(ikb, err) : nullptr;
        if (!qsa_s[i].ik) return false;
        kv_bytes += 2 * kvb + ikb;
      } else {
        const std::string lp = lpre + ".linear_attn";
        GdnW& g = lw.gdn;
        if (!stage_linear(lp + ".in_proj_qkv", g.qkv, true, err) || !stage_linear(lp + ".in_proj_z", g.z, true, err) ||
            !stage_linear(lp + ".in_proj_a", g.a, false, err) || !stage_linear(lp + ".in_proj_b", g.b, false, err) ||
            !stage_linear(lp + ".out_proj", g.out, true, err))
          return false;
        const TensorView *cw = nullptr, *nw = nullptr;
        g.conv = put_tensor(lp + ".conv1d.weight", err, &cw);
        g.norm = g.conv ? put_tensor(lp + ".norm.weight", err, &nw) : nullptr;
        g.a_log = g.norm ? put_f32_tensor(lp + ".A_log", false, err) : nullptr;
        g.dt_bias = g.a_log ? put_f32_tensor(lp + ".dt_bias", false, err) : nullptr;
        if (!g.dt_bias) return false;
        g.flags = (cw->dtype == DType::F32 ? 1 : 8) | (nw->dtype == DType::F32 ? 2 : 0);
        gdn_s[i].conv_bytes = static_cast<size_t>(3) * C_gdn * 2;
        gdn_s[i].state_bytes = static_cast<size_t>(NV) * 128 * 128 * 4;
        gdn_s[i].conv_tail = dalloc(gdn_s[i].conv_bytes, err);
        gdn_s[i].state = gdn_s[i].conv_tail ? dalloc(gdn_s[i].state_bytes, err) : nullptr;
        if (!gdn_s[i].state) return false;
        kv_bytes += gdn_s[i].conv_bytes + gdn_s[i].state_bytes;
      }
      if (store.find(lpre + ".ple.key_proj.weight")) {
        if (!stage_ple(lpre, lw.ple, err)) return false;
        ple_layer = i;
        const int taps = static_cast<int>(cfg.ple_conv_kernel_size > 0 ? cfg.ple_conv_kernel_size : 4);
        const int dil = static_cast<int>(cfg.ngram_size > 0 ? cfg.ngram_size : 3);
        ple_tail_bytes = static_cast<size_t>((taps - 1) * dil) * S * D * 2;
        ple_tail_buf = dalloc(ple_tail_bytes, err);
        if (!ple_tail_buf) return false;
        kv_bytes += ple_tail_bytes;
      }
      if (!stage_linear(lpre + ".mlp.gate", lw.router, true, err) ||
          !stage_linear(lpre + ".mlp.shared_expert.gate_proj", lw.sh_gate, true, err) ||
          !stage_linear(lpre + ".mlp.shared_expert.up_proj", lw.sh_up, true, err) ||
          !stage_linear(lpre + ".mlp.shared_expert.down_proj", lw.sh_down, true, err) ||
          !stage_linear(lpre + ".mlp.shared_expert_gate", lw.sh_egate, false, err))
        return false;
      if (!stage_experts(lpre, lw.ex, host_w, host_s, err)) return false;
      if (i % 8 == 7)
        std::fprintf(stderr, "[xpu] loaded %d/%d layers (%.2f GB in VRAM)\n", i + 1, Ln, static_cast<double>(vram_weight_bytes) / 1e9);
    }
    host_w.reset();
    host_s.reset();
    quant_buf.reset();
    quant_scratch = nullptr;
    if (!dev.synchronize(err)) return false;

    if (!alloc_workspaces(err)) return false;
    if (!reset_state(err)) return false;

    stats.device_weight_bytes = vram_weight_bytes - kv_bytes;  // VRAM weights only; state is device_kv_bytes
    stats.device_kv_bytes = kv_bytes;
    stats.ple_zero_copy_active = ple_host;  // PLE rows are read in place from host USM
    stats.cuda_graph_active = false;
    stats.load_ms = elapsed_ms(t0);
    const uint64_t total_vram = dev.info().vram_bytes;
    std::fprintf(stderr,
                 "[xpu] memory split: VRAM %.2f GB (core weights %.2f GB + GDN/QSA/PLE state %.2f GB + workspaces) | host USM %.2f GB (PLE shards) | VRAM total %.1f GB\n",
                 static_cast<double>(vram_weight_bytes + workspace_bytes) / 1e9,
                 static_cast<double>(vram_weight_bytes - kv_bytes) / 1e9, static_cast<double>(kv_bytes) / 1e9,
                 static_cast<double>(host_usm_bytes) / 1e9, static_cast<double>(total_vram) / 1e9);
    return true;
  }

  uint64_t workspace_bytes = 0;
  void* walloc(size_t bytes, std::string& err) {
    Buffer b = dev.alloc_device(bytes, err);
    if (!b) return nullptr;
    void* p = b.ptr();
    workspace_bytes += b.bytes();
    pool.push_back(std::move(b));
    return p;
  }

  bool alloc_workspaces(std::string& err) {
    const size_t r = static_cast<size_t>(R);
    const size_t ple_emb = static_cast<size_t>(16) * 128;
    h_tok_in = dev.alloc_host(r * 4, err);
    h_ngram = h_tok_in ? dev.alloc_host(r * 3 * 4, err) : Buffer();
    h_tok_out = h_ngram ? dev.alloc_host(64, err) : Buffer();
    if (!h_tok_out) return false;
    struct A { void** p; size_t bytes; };
    const A allocs[] = {{&d_tokens, r * 4},
                        {&d_ngram, r * 3 * 4},
                        {&d_h, r * W * 2},
                        {&d_normed, r * W * 2},
                        {&d_hc_down, r * LR * 2},
                        {&d_hc_low, r * LR * 2},
                        {&d_hc_up, r * W * 2},
                        {&d_inj_raw, r * S * 2},
                        {&d_inj, r * S * 2},
                        {&d_mixed, r * D * 2},
                        {&d_branch, r * D * 2},
                        {&d_qkv, r * std::max(C_gdn, 2 * QH * QD) * 2},
                        {&d_z, r * std::max(NV * 128, QH * QD) * 2},
                        {&d_a, r * NV * 2},
                        {&d_b, r * NV * 2},
                        {&d_knew, r * QKV * QD * 2},
                        {&d_vnew, r * QKV * QD * 2},
                        {&d_idxqk, r * (IH + 1) * ID * 2},
                        {&d_router, r * E * 2},
                        {&d_picks, r * top_k * 4},
                        {&d_rw, r * top_k * 2},
                        {&d_logits, static_cast<size_t>(V) * 2},
                        {&d_argmax, 16},
                        {&w_qn, r * QH * QD * 2},
                        {&w_iq, r * std::max(IH, 1) * ID * 2},
                        {&w_scores, r * MAXBLK * 4},
                        {&w_sel, r * std::max(BUDGET, 1) * 4},
                        {&w_cnt, r * 4},
                        {&w_probs, r * QH * MAXATT * 4},
                        {&w_emb, r * ple_emb * 2},
                        {&w_keys, r * W * 2},
                        {&w_vals, r * D * 2},
                        {&w_gated, r * W * 2},
                        {&w_pss, r * S * 4},
                        {&w_nrow, r * W * 2},
                        {&w_h, r * top_k * MI * 2},
                        {&w_eo, r * top_k * D * 2},
                        {&w_sg, r * SI * 2},
                        {&w_su, r * SI * 2},
                        {&w_sa, r * SI * 2},
                        {&w_so, r * D * 2},
                        {&w_sgate, r * 2 + 16}};
    for (const A& a : allocs) {
      *a.p = walloc(a.bytes, err);
      if (!*a.p) return false;
    }
    return true;
  }

  bool reset_state(std::string& err) {
    pos = 0;
    const int32_t eos = static_cast<int32_t>(cfg.eos_token_id >= 0 ? cfg.eos_token_id : 248044);
    ple_hist[0] = ple_hist[1] = eos;
    if (ple_tail_buf && !dev.fill(ple_tail_buf, 0, ple_tail_bytes, err)) return false;
    for (const GdnS& g : gdn_s) {
      if (g.conv_tail && !dev.fill(g.conv_tail, 0, g.conv_bytes, err)) return false;
      if (g.state && !dev.fill(g.state, 0, g.state_bytes, err)) return false;
    }
    return dev.synchronize(err);
  }

  // ---------------------------------------------------------------------------------------------
  // forward pass
  // ---------------------------------------------------------------------------------------------
  // y[rows, n] = x[rows, k] . W^T, up to 8 rows per launch (one weight read each).
  bool gemv(const XW& w, void* x, void* y, int rows, std::string& err) {
    for (int r0 = 0; r0 < rows; r0 += geom::kGemvMaxRows) {
      const int rr = std::min<int>(geom::kGemvMaxRows, rows - r0);
      void* xp = off(x, static_cast<size_t>(r0) * w.k * 2);
      void* yp = off(y, static_cast<size_t>(r0) * w.n * 2);
      const Dim3 g = D1(ceil_div(w.n, geom::kGemvCols)), l = D1(geom::kGemvWg);
      bool ok = false;
      switch (w.fmt) {
        case XW::BF16: ok = K.gemv_bf16.launch(g, l, err, xp, w.w, yp, I(rr), I(w.n), I(w.k)); break;
        case XW::W8A16: ok = K.gemv_w8a16.launch(g, l, err, xp, w.w, w.rs, yp, I(rr), I(w.n), I(w.k)); break;
        case XW::MXFP8: ok = K.gemv_mxfp8.launch(g, l, err, xp, w.w, w.s, yp, I(rr), I(w.n), I(w.k)); break;
        case XW::NVFP4: ok = K.gemv_nvfp4.launch(g, l, err, xp, w.w, w.s, w.gs, yp, I(rr), I(w.n), I(w.k)); break;
      }
      if (!ok) return false;
    }
    return true;
  }

  bool run_hc(const HcW& hc, int rows, std::string& err) {
    if (!K.hc_norm.launch(D1(rows * S), D1(geom::kNormWg), err, d_h, hc.norm, d_normed, I(D), I(S), eps)) return false;
    if (!gemv(hc.down, d_normed, d_hc_down, rows, err)) return false;
    if (!K.hc_act.launch(D1(ceil_div(static_cast<long long>(rows) * LR, geom::kElemWg)), D1(geom::kElemWg), err, d_hc_down,
                         d_hc_low, L(static_cast<long long>(rows) * LR), I(S), I(0)))
      return false;
    if (!gemv(hc.up, d_hc_low, d_hc_up, rows, err)) return false;
    if (!K.hc_mix.launch(D2(ceil_div(D, geom::kElemWg), rows), D1(geom::kElemWg), err, d_normed, d_hc_up, d_mixed, I(rows), I(D), I(S)))
      return false;
    if (hc.has_inject) {
      if (!gemv(hc.inject, d_normed, d_inj_raw, rows, err)) return false;
      if (!K.hc_act.launch(D1(ceil_div(static_cast<long long>(rows) * S, geom::kElemWg)), D1(geom::kElemWg), err, d_inj_raw,
                           d_inj, L(static_cast<long long>(rows) * S), I(S), I(1)))
        return false;
    }
    return true;
  }

  bool writeback(int rows, std::string& err) {
    const long long count = static_cast<long long>(rows) * S * D;
    return K.hc_wb.launch(D1(ceil_div(count, geom::kElemWg)), D1(geom::kElemWg), err, d_h, d_branch, d_inj, d_h, L(count), I(D), I(S),
                          I(0));
  }

  bool run_ple(const LayerW& lw, int rows, std::string& err) {
    const PleW& p = lw.ple;
    const int taps = static_cast<int>(cfg.ple_conv_kernel_size > 0 ? cfg.ple_conv_kernel_size : 4);
    const int dil = static_cast<int>(cfg.ngram_size > 0 ? cfg.ngram_size : 3);
    const int emb_dim = p.heads * p.head_dim;
    if (!K.ple_gather.launch(D2(p.heads, rows), D1(geom::kPleGatherWg), err, d_ngram, p.shard_w, p.shard_s, p.shard_gs, p.mult,
                             p.offs, p.vsz, p.order, w_emb, I(p.heads), I(p.head_dim), I(p.max_n), I(p.n_shards), L(p.rows_per_shard)))
      return false;
    XW key = p.key, val = p.val;
    if (key.k != emb_dim || val.k != emb_dim) return err = "PLE projection K does not match heads * head_dim", false;
    if (!gemv(key, w_emb, w_keys, rows, err) || !gemv(val, w_emb, w_vals, rows, err)) return false;
    if (!K.ple_gate.launch(D1(rows), D1(geom::kPleGateWg), err, w_keys, w_vals, d_h, p.nk, p.nq, w_gated, w_pss, eps, I(D), I(S)))
      return false;
    if (!K.ple_mix.launch(D2(ceil_div(S * D, geom::kElemWg), rows), D1(geom::kElemWg), err, w_gated, w_pss, p.nc, ple_tail_buf,
                          p.conv, d_h, d_h, w_nrow, eps, I(D), I(S), I(taps), I(dil)))
      return false;
    const int nt = (taps - 1) * dil;
    if (nt > 0 && !K.ple_tail.launch(D1(ceil_div(S * D, geom::kElemWg)), D1(geom::kElemWg), err, w_nrow, ple_tail_buf, I(rows), I(S * D), I(nt)))
      return false;
    return true;
  }

  bool run_qsa(int li, const LayerW& lw, int rows, std::string& err) {
    const QsaW& q = lw.qsa;
    const QsaS& st = qsa_s[li];
    if (!gemv(q.q, d_mixed, d_qkv, rows, err) || !gemv(q.k, d_mixed, d_knew, rows, err) ||
        !gemv(q.v, d_mixed, d_vnew, rows, err) || !gemv(q.idx, d_mixed, d_idxqk, rows, err))
      return false;
    const int slots = QH + 2 * QKV + IH + 1;
    if (!K.qsa_prep.launch(D2(slots, rows), D1(geom::kQsaWg), err, d_qkv, d_knew, d_vnew, d_idxqk, q.qn, q.kn, q.iqn, q.ikn, st.k,
                           st.v, st.ik, w_qn, w_iq, I(pos), I(opts.max_ctx), I(QH), I(QKV), I(QD), I(ROT), I(IH), I(ID), theta, eps,
                           I(1)))
      return false;
    if (BUDGET > 0 && pos + rows > BUDGET) {  // at least one row attends sparsely
      if (!K.qsa_score.launch(D2(ceil_div(MAXBLK, 8), rows), D1(geom::kQsaScoreWg), err, w_iq, st.ik, w_scores, I(MAXBLK), I(pos),
                              I(opts.max_ctx), I(BUDGET), I(CR), I(IH), I(ID)))
        return false;
      if (!K.qsa_select.launch(D1(rows), D1(geom::kQsaWg), err, w_scores, w_sel, w_cnt, I(MAXBLK), I(pos), I(opts.max_ctx), I(BUDGET), I(CR)))
        return false;
    }
    if (!K.qsa_step.launch(D2(QH, rows), D1(geom::kQsaWg), err, w_qn, d_qkv, st.k, st.v, w_sel, w_cnt, w_probs, d_z, I(pos),
                           I(opts.max_ctx), I(BUDGET), I(MAXATT), I(QH), I(QKV), I(QD)))
      return false;
    XW o = q.o;
    return gemv(o, d_z, d_branch, rows, err);
  }

  bool run_gdn(int li, const LayerW& lw, int rows, std::string& err) {
    const GdnW& g = lw.gdn;
    const GdnS& st = gdn_s[li];
    if (!gemv(g.qkv, d_mixed, d_qkv, rows, err) || !gemv(g.z, d_mixed, d_z, rows, err) || !gemv(g.a, d_mixed, d_a, rows, err) ||
        !gemv(g.b, d_mixed, d_b, rows, err))
      return false;
    if (!K.gdn.launch(D1(NV), D1(geom::kGdnWg), err, d_qkv, d_z, d_b, d_a, st.conv_tail, g.conv, g.a_log, g.dt_bias, g.norm, eps,
                      I(rows), d_z, st.state, I(NK), I(NV), I(1), I(g.flags)))
      return false;
    if (!K.gdn_tail.launch(D1(ceil_div(C_gdn, geom::kElemWg)), D1(geom::kElemWg), err, d_qkv, st.conv_tail, I(rows), I(C_gdn))) return false;
    return gemv(g.out, d_z, d_branch, rows, err);
  }

  bool run_moe(const LayerW& lw, int rows, std::string& err) {
    if (!gemv(lw.router, d_mixed, d_router, rows, err)) return false;
    if (!K.route.launch(D1(rows), D1(geom::kRouteWg), err, d_router, d_picks, d_rw, I(E), I(top_k))) return false;
    const ExpertT& ex = lw.ex;
    const long long slots = static_cast<long long>(rows) * top_k;
    if (!K.moe_gu.launch(D2(ceil_div(MI, geom::kGemvCols), static_cast<uint32_t>(slots)), D1(geom::kMoeWg), err, d_mixed, d_picks, ex.gw,
                         ex.gsc, ex.ggs, ex.uw, ex.usc, ex.ugs, w_h, I(top_k), I(D), I(MI), I(ex.E)))
      return false;
    if (!K.moe_down.launch(D2(ceil_div(D, geom::kGemvCols), static_cast<uint32_t>(slots)), D1(geom::kMoeWg), err, w_h, d_picks, ex.dw,
                           ex.dsc, ex.dgs, w_eo, I(top_k), I(D), I(MI), I(ex.E)))
      return false;
    if (!gemv(lw.sh_gate, d_mixed, w_sg, rows, err) || !gemv(lw.sh_up, d_mixed, w_su, rows, err)) return false;
    const long long cnt = static_cast<long long>(rows) * SI;
    if (!K.dense_act.launch(D1(ceil_div(cnt, geom::kElemWg)), D1(geom::kElemWg), err, w_sg, w_su, w_sa, L(cnt))) return false;
    if (!gemv(lw.sh_down, w_sa, w_so, rows, err) || !gemv(lw.sh_egate, d_mixed, w_sgate, rows, err)) return false;
    return K.moe_mix.launch(D2(ceil_div(D, 128), rows), D1(128), err, w_eo, d_rw, w_so, w_sgate, d_branch, I(D), I(top_k), I(rows), I(1));
  }

  // Enqueues the full 40-layer pass over `rows` tokens already staged in d_tokens / d_ngram.
  bool forward(int rows, bool compute_next, std::string& err) {
    if (!K.embed.launch(D2(ceil_div(D, geom::kElemWg), rows), D1(geom::kElemWg), err, d_tokens, embed_w, d_h, I(rows), I(D), I(S), I(V)))
      return false;
    for (size_t i = 0; i < layers.size(); ++i) {
      const LayerW& lw = layers[i];
      if (lw.ple.present && !run_ple(lw, rows, err)) return false;
      if (!run_hc(lw.attn_hc, rows, err)) return false;
      if (!(lw.is_qsa ? run_qsa(static_cast<int>(i), lw, rows, err) : run_gdn(static_cast<int>(i), lw, rows, err))) return false;
      if (!writeback(rows, err)) return false;
      if (!run_hc(lw.mlp_hc, rows, err)) return false;
      if (!run_moe(lw, rows, err)) return false;
      if (!writeback(rows, err)) return false;
    }
    if (!compute_next) return true;
    if (rows > 1 && !dev.copy(d_h, off(d_h, static_cast<size_t>(rows - 1) * W * 2), static_cast<size_t>(W) * 2, err)) return false;
    if (!run_hc(readout_hc, 1, err)) return false;
    if (!gemv(lm_head, d_mixed, d_logits, 1, err)) return false;
    return K.argmax.launch(D1(1), D1(geom::kArgmaxWg), err, d_logits, d_argmax, I(V));
  }

  // Stages tokens + 3-gram ids, runs one chunk, optionally reads the greedy next token back.
  bool run_chunk(const uint32_t* tokens, int rows, bool compute_next, uint32_t& next_token, std::string& err) {
    if (rows <= 0 || rows > R || pos + rows > opts.max_ctx) return err = "invalid chunk rows or max_ctx exceeded", false;
    const int32_t eos = static_cast<int32_t>(cfg.eos_token_id >= 0 ? cfg.eos_token_id : 248044);
    auto* ht = h_tok_in.as<int32_t>();
    auto* hn = h_ngram.as<int32_t>();
    for (int r = 0; r < rows; ++r) {
      const int32_t tok = static_cast<int32_t>(tokens[r]);
      ht[r] = tok;
      hn[r * 3 + 0] = tok;
      bool cut = false;
      for (int j = 1; j < 3; ++j) {
        const int32_t old = ple_hist[2 - j];
        hn[r * 3 + j] = cut ? eos : old;
        cut = cut || (old == eos);
      }
      ple_hist[0] = ple_hist[1];
      ple_hist[1] = tok;
    }
    if (!dev.copy(d_tokens, ht, static_cast<size_t>(rows) * 4, err)) return false;
    if (ple_layer >= 0 && !dev.copy(d_ngram, hn, static_cast<size_t>(rows) * 12, err)) return false;
    if (!forward(rows, compute_next, err)) return false;
    pos += rows;
    if (compute_next && !dev.copy(h_tok_out.ptr(), d_argmax, 4, err)) return false;
    if (!dev.synchronize(err)) return false;  // host staging (tokens) is reused by the next chunk
    if (compute_next) next_token = static_cast<uint32_t>(*h_tok_out.as<int32_t>());
    return true;
  }
};

// =================================================================================================
// Public API
// =================================================================================================
Qwen4Engine::Qwen4Engine() : impl_(std::make_unique<Impl>()) {}
Qwen4Engine::~Qwen4Engine() = default;

bool Qwen4Engine::load(const std::string& model_dir, const Qwen4EngineOptions& opts, std::string& err) {
  return impl_->load(model_dir, opts, err);
}

void Qwen4Engine::reset() {
  std::string err;
  if (!impl_->reset_state(err)) std::fprintf(stderr, "[xpu] reset failed: %s\n", err.c_str());
}

bool Qwen4Engine::prefill(const std::vector<uint32_t>& tokens, uint32_t& next_token, std::string& err) {
  if (tokens.empty()) return err = "empty prompt", false;
  const auto t0 = Clock::now();
  const int n = static_cast<int>(tokens.size());
  const int chunk = impl_->R;
  for (int off = 0; off < n; off += chunk) {
    const int rows = std::min(chunk, n - off);
    if (!impl_->run_chunk(tokens.data() + off, rows, off + rows == n, next_token, err)) return false;
  }
  impl_->stats.prefill_ms = elapsed_ms(t0);
  impl_->stats.prompt_tokens = n;
  return true;
}

bool Qwen4Engine::decode_step(uint32_t token_id, uint32_t& next_token, std::string& err) {
  return impl_->run_chunk(&token_id, 1, true, next_token, err);
}

bool Qwen4Engine::generate_greedy(const std::vector<uint32_t>& prompt_tokens, int max_new_tokens,
                                  const std::function<bool(uint32_t)>& on_token, std::vector<uint32_t>& generated,
                                  std::string& err) {
  generated.clear();
  if (max_new_tokens <= 0) return true;
  uint32_t tok = 0;
  if (!prefill(prompt_tokens, tok, err)) return false;
  const auto t0 = Clock::now();
  const uint32_t eos = static_cast<uint32_t>(eos_token_id());
  auto is_stop = [&](uint32_t t) { return t == eos || t == 248046u /* <|im_end|> */; };
  generated.push_back(tok);
  bool keep_going = (!on_token || on_token(tok)) && !is_stop(tok) && static_cast<int>(generated.size()) < max_new_tokens;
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
