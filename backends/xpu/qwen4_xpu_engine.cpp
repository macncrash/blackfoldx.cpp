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
#include <fstream>
#include <limits>
#include <numeric>
#include <set>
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

uint16_t f32_to_bf16(float x) {
  uint32_t bits;
  std::memcpy(&bits, &x, 4);
  if ((bits & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((bits >> 16) | 0x40u);
  return static_cast<uint16_t>((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

float e4m3_to_f32(uint8_t code) {
  const uint32_t e = (code >> 3) & 15u, m = code & 7u;
  if (e == 15u && m == 7u) return std::numeric_limits<float>::quiet_NaN();
  float v = 0.0f;
  if (e == 0u) {
    v = static_cast<float>(m) * (1.0f / 512.0f);
  } else {
    const uint32_t bits = ((e + 120u) << 23) | (m << 20);
    std::memcpy(&v, &bits, 4);
  }
  return (code & 128u) ? -v : v;
}

float fp4_to_f32(uint8_t code) {
  static constexpr float kLut[16] = {
      0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
      -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
  return kLut[code & 15u];
}

float ue8m0_to_f32(uint8_t u) {
  if (u == 255u) return 0.0f;
  uint32_t bits = (u == 0u) ? 0x00400000u : (static_cast<uint32_t>(u) << 23);
  float f;
  std::memcpy(&f, &bits, 4);
  return f;
}

int effective_upload_threads(int opt_threads) {
  if (const char* env = std::getenv("BLACKFOLD_XPU_UPLOAD_THREADS")) {
    const int n = std::atoi(env);
    if (n >= 1) return n;
  }
  return std::max(1, opt_threads);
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
  bool fp8 = false;
  bool cpu_gather = false;
  XW key, val;
  void *nk = nullptr, *nq = nullptr, *nc = nullptr, *conv = nullptr;
  void *shard_w = nullptr, *shard_s = nullptr, *shard_gs = nullptr;  // device arrays of (host or device) pointers
  void *mult = nullptr, *offs = nullptr, *vsz = nullptr, *order = nullptr;
  float global_scale = 1.0f;
  std::vector<int64_t> h_mult, h_offs, h_vsz;
  std::vector<int32_t> h_order;
  std::vector<std::vector<uint8_t>> cpu_shard_w, cpu_shard_s;
  std::vector<const uint8_t*> cpu_shard_w_ptr, cpu_shard_s_ptr;
  std::vector<size_t> cpu_shard_w_bytes, cpu_shard_s_bytes;
  bool cpu_mmap = false;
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
  Kernel gemv_bf16, gemv_w8a16, gemv_mxfp8, gemv_nvfp4, quantize, quantize_nvfp4_bf16, quantize_nvfp4_mxfp8, embed,
      hc_norm, hc_act, hc_mix, hc_wb, gdn, gdn_tail, qsa_prep, qsa_score, qsa_select, qsa_step, ple_gather,
      ple_gather_fp8, ple_gate, ple_mix, ple_tail, route, moe_gu, moe_down, dense_act, moe_mix, argmax;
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
  Buffer h_tok_in, h_ngram, h_tok_out, h_ple_emb;  // pinned host staging for tokens (+ CPU PLE gather)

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

  bool ensure_quant_scratch(size_t bytes, std::string& err) {
    if (quant_scratch && bytes <= quant_scratch_bytes) return true;
    if (!dev.synchronize(err)) return false;
    quant_buf = dev.alloc_device(bytes, err);
    if (!quant_buf) return false;
    quant_scratch = quant_buf.ptr();
    quant_scratch_bytes = bytes;
    return true;
  }

  bool ensure_quant_scale_scratch(size_t bytes, std::string& err) {
    if (quant_scale_scratch && bytes <= quant_scale_scratch_bytes) return true;
    if (!dev.synchronize(err)) return false;
    quant_scale_buf = dev.alloc_device(bytes, err);
    if (!quant_scale_buf) return false;
    quant_scale_scratch = quant_scale_buf.ptr();
    quant_scale_scratch_bytes = bytes;
    return true;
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
      if (allow_w8a16 && opts.quantize_w4a16_dense && out.n >= 64 && out.k >= 256 && (out.k % 32) == 0) {
        out.fmt = XW::NVFP4;
        const size_t total = static_cast<size_t>(out.n) * out.k;
        const auto* src16 = reinterpret_cast<const uint16_t*>(w->data);
        float amax = 0.0f;
        for (size_t i = 0; i < total; ++i) {
          const float a = std::fabs(bf16_to_f32(src16[i]));
          if (a == a && a > amax) amax = a;
        }
        out.gs = amax > 0.0f ? (amax / (6.0f * 448.0f)) : 1.0f;
        out.w = dalloc(static_cast<size_t>(out.n) * (out.k / 2), err);
        out.s = dalloc(static_cast<size_t>(out.n) * (out.k / 16), err);
        if (!out.w || !out.s) return false;
        const size_t row_bytes = static_cast<size_t>(out.k) * 2;
        const int chunk_rows = static_cast<int>(std::max<size_t>(1, (256u << 20) / row_bytes));
        const size_t scratch_bytes = static_cast<size_t>(std::min(out.n, chunk_rows)) * row_bytes;
        if (!ensure_quant_scratch(scratch_bytes, err)) return false;
        for (int r0 = 0; r0 < out.n; r0 += chunk_rows) {
          const int rr = std::min(chunk_rows, out.n - r0);
          if (!dev.upload(quant_scratch, w->data + static_cast<size_t>(r0) * row_bytes, rr * row_bytes, err)) return false;
          const int64_t nb = static_cast<int64_t>(rr) * (out.k / 16);
          if (!K.quantize_nvfp4_bf16.launch(D1(ceil_div(nb, geom::kElemWg)), D1(geom::kElemWg), err, quant_scratch,
                                            off(out.w, static_cast<size_t>(r0) * (out.k / 2)),
                                            off(out.s, static_cast<size_t>(r0) * (out.k / 16)), out.gs, L(nb)))
            return false;
        }
        return true;
      }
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
        if (!ensure_quant_scratch(scratch_bytes, err)) return false;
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
      out.k = static_cast<int>(w->shape[1]);
      if (allow_w8a16 && opts.quantize_w4a16_dense && out.n >= 64 && out.k >= 256 && (out.k % 32) == 0) {
        out.fmt = XW::NVFP4;
        const size_t nblk32 = static_cast<size_t>(out.n) * (out.k / 32);
        const auto* wp = w->data;
        const auto* sp = s->data;
        float amax = 0.0f;
        for (size_t b = 0; b < nblk32; ++b) {
          const float sx = ue8m0_to_f32(sp[b]);
          if (sx == 0.0f) continue;
          float bm = 0.0f;
          const uint8_t* p = wp + b * 32;
          for (int i = 0; i < 32; ++i) {
            const float a = std::fabs(e4m3_to_f32(p[i]));
            if (a == a && a > bm) bm = a;
          }
          const float v = bm * sx;
          if (v > amax) amax = v;
        }
        out.gs = amax > 0.0f ? (amax / (6.0f * 448.0f)) : 1.0f;
        out.w = dalloc(static_cast<size_t>(out.n) * (out.k / 2), err);
        out.s = dalloc(static_cast<size_t>(out.n) * (out.k / 16), err);
        if (!out.w || !out.s) return false;
        const size_t w_row = static_cast<size_t>(out.k);
        const size_t s_row = static_cast<size_t>(out.k / 32);
        const int chunk_rows = static_cast<int>(std::max<size_t>(1, (256u << 20) / w_row));
        if (!ensure_quant_scratch(static_cast<size_t>(std::min(out.n, chunk_rows)) * w_row, err)) return false;
        if (!ensure_quant_scale_scratch(static_cast<size_t>(std::min(out.n, chunk_rows)) * s_row, err)) return false;
        for (int r0 = 0; r0 < out.n; r0 += chunk_rows) {
          const int rr = std::min(chunk_rows, out.n - r0);
          if (!dev.upload(quant_scratch, w->data + static_cast<size_t>(r0) * w_row, rr * w_row, err)) return false;
          if (!dev.upload(quant_scale_scratch, s->data + static_cast<size_t>(r0) * s_row, rr * s_row, err)) return false;
          const int64_t nb = static_cast<int64_t>(rr) * (out.k / 16);
          if (!K.quantize_nvfp4_mxfp8.launch(D1(ceil_div(nb, geom::kElemWg)), D1(geom::kElemWg), err, quant_scratch,
                                             quant_scale_scratch, off(out.w, static_cast<size_t>(r0) * (out.k / 2)),
                                             off(out.s, static_cast<size_t>(r0) * (out.k / 16)), out.gs, L(nb)))
            return false;
        }
        return true;
      }
      out.fmt = XW::MXFP8;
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
  Buffer quant_buf, quant_scale_buf;
  void* quant_scratch = nullptr;
  void* quant_scale_scratch = nullptr;
  size_t quant_scratch_bytes = 0;
  size_t quant_scale_scratch_bytes = 0;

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
      std::vector<size_t> order_w(E), order_s(E);
      std::iota(order_w.begin(), order_w.end(), 0);
      std::iota(order_s.begin(), order_s.end(), 0);
      std::sort(order_w.begin(), order_w.end(), [&](size_t a, size_t b) { return wt[a]->data < wt[b]->data; });
      std::sort(order_s.begin(), order_s.end(), [&](size_t a, size_t b) { return st[a]->data < st[b]->data; });
      const int nth = effective_upload_threads(opts.upload_threads);
      parallel_for(nth, static_cast<size_t>(E), [&](size_t idx) {
        const size_t e = order_w[idx];
        std::memcpy(static_cast<char*>(host_w.ptr()) + wofs[e], wt[e]->data, wt[e]->nbytes);
      });
      parallel_for(nth, static_cast<size_t>(E), [&](size_t idx) {
        const size_t e = order_s[idx];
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
    const TensorView* gs_fp8 = store.find(epre + ".ngram_embedding.weight_scale");
    if (!mult || !offs || !vszs || (!gs2 && !gs_fp8))
      return err = "missing PLE metadata tensors under " + epre, false;
    const int n_shards = static_cast<int>(cfg.split_ngram_parts > 0 ? cfg.split_ngram_parts : 128);
    const int heads = static_cast<int>(offs->shape[0]);
    const int hpn = static_cast<int>(cfg.heads_per_ngram > 0 ? cfg.heads_per_ngram : 8);

    std::vector<const TensorView*> tw(n_shards), ts(n_shards, nullptr);
    size_t ple_bytes = 0;
    const TensorView* tw0 = store.find(epre + ".ngram_embedding.shard_0.weight");
    if (!tw0) return err = "missing PLE shard 0 under " + epre, false;
    const bool is_fp8 = (tw0->dtype == DType::F8_E4M3);
    ple.fp8 = is_fp8;

    float global_scale = 1.0f;
    if (is_fp8) {
      const TensorView* gtv = gs_fp8 ? gs_fp8 : gs2;
      if (gtv->dtype == DType::BF16) {
        uint16_t raw = 0;
        std::memcpy(&raw, gtv->data, 2);
        global_scale = bf16_to_f32(raw);
      } else if (gtv->dtype == DType::F32) {
        std::memcpy(&global_scale, gtv->data, 4);
      } else {
        return err = "unsupported PLE FP8 weight_scale dtype", false;
      }
    } else {
      if (!gs2 || gs2->dtype != DType::F32) return err = "missing NVFP4 PLE weight_scale_2", false;
      std::memcpy(&global_scale, gs2->data, 4);
    }
    ple.global_scale = global_scale;
    std::vector<float> shard_gs(n_shards, global_scale);
    std::vector<int32_t> head_order(heads);
    for (int h = 0; h < heads; ++h) head_order[h] = 2 + (h / hpn);

    for (int s = 0; s < n_shards; ++s) {
      const std::string sp = epre + ".ngram_embedding.shard_" + std::to_string(s);
      tw[s] = store.find(sp + ".weight");
      if (!tw[s]) return err = "missing PLE shard " + sp, false;
      ple_bytes += tw[s]->nbytes;
      if (!is_fp8) {
        ts[s] = store.find(sp + ".weight_scale");
        if (!ts[s]) return err = "missing PLE shard scale " + sp, false;
        ple_bytes += ts[s]->nbytes;
      }
    }
    ple.rows_per_shard = tw[0]->shape[0];

    // Placement: BLACKFOLD_XPU_PLE=device|host|cpu|mmap|auto
    //   auto: device if VRAM >= 40 GiB; host USM if PLE <= 14 GB (NVFP4 11.5 GB);
    //   mmap + post-load page-cache warm otherwise (e.g., 20.5 GB FP8 PLE on 32 GB VM).
    enum class PleMode { Device, HostUsm, CpuRam, CpuMmap };
    const char* mode = std::getenv("BLACKFOLD_XPU_PLE");
    const uint64_t vram = dev.info().vram_bytes;
    PleMode pm = PleMode::HostUsm;
    if (vram >= kPleHostThreshold) pm = PleMode::Device;
    else if (ple_bytes > 14ull * 1000 * 1000 * 1000) pm = PleMode::CpuMmap;
    if (mode) {
      if (std::strcmp(mode, "device") == 0) pm = PleMode::Device;
      else if (std::strcmp(mode, "host") == 0) pm = PleMode::HostUsm;
      else if (std::strcmp(mode, "cpu") == 0) pm = PleMode::CpuRam;
      else if (std::strcmp(mode, "mmap") == 0) pm = PleMode::CpuMmap;
    }

    std::vector<size_t> shard_order(n_shards);
    std::iota(shard_order.begin(), shard_order.end(), 0);
    std::sort(shard_order.begin(), shard_order.end(), [&](size_t a, size_t b) { return tw[a]->data < tw[b]->data; });
    const int nth = effective_upload_threads(opts.upload_threads);

    std::vector<uint64_t> pw(n_shards, 0), ps(n_shards, 0);
    if (pm == PleMode::HostUsm) {
      std::vector<Buffer> bufs(is_fp8 ? n_shards : 2 * n_shards);
      bool ok = true;
      std::string host_err;
      for (int s = 0; s < n_shards; ++s) {
        if (is_fp8) {
          bufs[s] = dev.alloc_host(tw[s]->nbytes, host_err);
          if (!bufs[s]) { ok = false; break; }
        } else {
          bufs[2 * s] = dev.alloc_host(tw[s]->nbytes, host_err);
          bufs[2 * s + 1] = dev.alloc_host(ts[s]->nbytes, host_err);
          if (!bufs[2 * s] || !bufs[2 * s + 1]) { ok = false; break; }
        }
      }
      if (!ok) {
        std::fprintf(stderr, "[xpu] note: PLE host USM alloc failed (%s); falling back to host RAM CPU gather\n",
                     host_err.c_str());
        bufs.clear();
        pm = PleMode::CpuRam;
      } else {
        std::fprintf(stderr, "[xpu] PLE (%s): %d shards, %.2f GB -> pinned host USM (VRAM %.1f GB)\n",
                     is_fp8 ? "FP8 E4M3" : "NVFP4", n_shards, static_cast<double>(ple_bytes) / 1e9,
                     static_cast<double>(vram) / 1e9);
        parallel_for(nth, static_cast<size_t>(n_shards), [&](size_t idx) {
          const size_t s = shard_order[idx];
          if (is_fp8) {
            std::memcpy(bufs[s].ptr(), tw[s]->data, tw[s]->nbytes);
          } else {
            std::memcpy(bufs[2 * s].ptr(), tw[s]->data, tw[s]->nbytes);
            std::memcpy(bufs[2 * s + 1].ptr(), ts[s]->data, ts[s]->nbytes);
          }
        });
        for (int s = 0; s < n_shards; ++s) {
          if (is_fp8) {
            pw[s] = reinterpret_cast<uint64_t>(bufs[s].ptr());
            host_usm_bytes += bufs[s].bytes();
          } else {
            pw[s] = reinterpret_cast<uint64_t>(bufs[2 * s].ptr());
            ps[s] = reinterpret_cast<uint64_t>(bufs[2 * s + 1].ptr());
            host_usm_bytes += bufs[2 * s].bytes() + bufs[2 * s + 1].bytes();
          }
        }
        for (auto& b : bufs) pool.push_back(std::move(b));
      }
    }

    if (pm == PleMode::CpuRam || pm == PleMode::CpuMmap) {
      ple.cpu_gather = true;
      ple_host = true;
      ple.cpu_shard_w_ptr.resize(n_shards, nullptr);
      if (!is_fp8) ple.cpu_shard_s_ptr.resize(n_shards, nullptr);
      if (pm == PleMode::CpuMmap) {
        ple.cpu_mmap = true;
        ple.cpu_shard_w_bytes.resize(n_shards, 0);
        if (!is_fp8) ple.cpu_shard_s_bytes.resize(n_shards, 0);
        std::fprintf(stderr, "[xpu] PLE (%s): %d shards, %.2f GB -> mmap CPU gather (post-load page-cache warm)\n",
                     is_fp8 ? "FP8 E4M3" : "NVFP4", n_shards, static_cast<double>(ple_bytes) / 1e9);
        for (int s = 0; s < n_shards; ++s) {
          ple.cpu_shard_w_ptr[s] = tw[s]->data;
          ple.cpu_shard_w_bytes[s] = tw[s]->nbytes;
          if (!is_fp8) {
            ple.cpu_shard_s_ptr[s] = ts[s]->data;
            ple.cpu_shard_s_bytes[s] = ts[s]->nbytes;
          }
        }
      } else {
        std::fprintf(stderr, "[xpu] PLE (%s): %d shards, %.2f GB -> host RAM CPU gather (VRAM %.1f GB)\n",
                     is_fp8 ? "FP8 E4M3" : "NVFP4", n_shards, static_cast<double>(ple_bytes) / 1e9,
                     static_cast<double>(vram) / 1e9);
        ple.cpu_shard_w.resize(n_shards);
        if (!is_fp8) ple.cpu_shard_s.resize(n_shards);
        for (size_t idx = 0; idx < static_cast<size_t>(n_shards); ++idx) {
          const size_t s = shard_order[idx];
          ple.cpu_shard_w[s].resize(tw[s]->nbytes);
          std::memcpy(ple.cpu_shard_w[s].data(), tw[s]->data, tw[s]->nbytes);
          ple.cpu_shard_w_ptr[s] = ple.cpu_shard_w[s].data();
          if (!is_fp8) {
            ple.cpu_shard_s[s].resize(ts[s]->nbytes);
            std::memcpy(ple.cpu_shard_s[s].data(), ts[s]->data, ts[s]->nbytes);
            ple.cpu_shard_s_ptr[s] = ple.cpu_shard_s[s].data();
          }
          host_usm_bytes += tw[s]->nbytes + (is_fp8 ? 0 : ts[s]->nbytes);
          if ((idx + 1) % 32 == 0)
            std::fprintf(stderr, "[xpu] PLE loaded %zu/%d shards (%.2f GB)\n", idx + 1, n_shards,
                         static_cast<double>(host_usm_bytes) / 1e9);
        }
      }
      ple.h_mult.resize(mult->shape[0]);
      std::memcpy(ple.h_mult.data(), mult->data, mult->nbytes);
      ple.h_offs.resize(heads);
      std::memcpy(ple.h_offs.data(), offs->data, offs->nbytes);
      ple.h_vsz.resize(heads);
      std::memcpy(ple.h_vsz.data(), vszs->data, vszs->nbytes);
      ple.h_order = head_order;
    } else if (pm == PleMode::Device) {
      ple_host = false;
      std::fprintf(stderr, "[xpu] PLE (%s): %d shards, %.2f GB -> device VRAM (VRAM %.1f GB)\n",
                   is_fp8 ? "FP8 E4M3" : "NVFP4", n_shards, static_cast<double>(ple_bytes) / 1e9,
                   static_cast<double>(vram) / 1e9);
      for (size_t idx = 0; idx < static_cast<size_t>(n_shards); ++idx) {
        const size_t s = shard_order[idx];
        void* a = put(tw[s]->data, tw[s]->nbytes, err);
        if (!a) return false;
        pw[s] = reinterpret_cast<uint64_t>(a);
        if (!is_fp8) {
          void* b = put(ts[s]->data, ts[s]->nbytes, err);
          if (!b) return false;
          ps[s] = reinterpret_cast<uint64_t>(b);
        }
      }
    } else {
      ple_host = true;
    }

    if (!ple.cpu_gather) {
      ple.shard_w = put(pw.data(), n_shards * 8, err);
      if (!is_fp8) ple.shard_s = ple.shard_w ? put(ps.data(), n_shards * 8, err) : nullptr;
      ple.shard_gs = (ple.shard_w && (is_fp8 || ple.shard_s)) ? put(shard_gs.data(), n_shards * 4, err) : nullptr;
      ple.mult = ple.shard_gs ? put(mult->data, mult->nbytes, err) : nullptr;
      ple.offs = ple.mult ? put(offs->data, offs->nbytes, err) : nullptr;
      ple.vsz = ple.offs ? put(vszs->data, vszs->nbytes, err) : nullptr;
      ple.order = ple.vsz ? put(head_order.data(), heads * 4, err) : nullptr;
      if (!ple.order) return false;
    }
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
                          {&K.gemv_nvfp4, "q4_gemv_nvfp4"},   {&K.quantize, "q4_quantize_w8a16"},
                          {&K.quantize_nvfp4_bf16, "q4_quantize_nvfp4_bf16"},
                          {&K.quantize_nvfp4_mxfp8, "q4_quantize_nvfp4_mxfp8"}, {&K.embed, "q4_embed_lookup"},
                          {&K.hc_norm, "q4_hc_norm_streams"}, {&K.hc_act, "q4_hc_act"},         {&K.hc_mix, "q4_hc_mix_gated"},
                          {&K.hc_wb, "q4_hc_writeback"},      {&K.gdn, "q4_gdn_step"},          {&K.gdn_tail, "q4_gdn_conv_tail"},
                          {&K.qsa_prep, "q4_qsa_prep"},       {&K.qsa_score, "q4_qsa_score"},   {&K.qsa_select, "q4_qsa_select"},
                          {&K.qsa_step, "q4_qsa_step"},       {&K.ple_gather, "q4_ple_gather"},
                          {&K.ple_gather_fp8, "q4_ple_gather_fp8"}, {&K.ple_gate, "q4_ple_gate"},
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
    R = std::clamp(opts.max_batch_rows > 0 ? opts.max_batch_rows : 256, 1, 256);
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

    const int Ln_full = static_cast<int>(cfg.num_hidden_layers);
    int Ln = Ln_full;
    if (const char* env = std::getenv("BLACKFOLD_XPU_MAX_LAYERS")) {
      const int cap = std::atoi(env);
      if (cap > 0 && cap < Ln) Ln = cap;
    }
    const bool skip_ple = std::getenv("BLACKFOLD_XPU_SKIP_PLE") && std::atoi(std::getenv("BLACKFOLD_XPU_SKIP_PLE")) != 0;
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
      if (!skip_ple && store.find(lpre + ".ple.key_proj.weight")) {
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
    quant_scale_buf.reset();
    quant_scratch = nullptr;
    quant_scale_scratch = nullptr;
    if (!dev.synchronize(err)) return false;

    if (!alloc_workspaces(err)) return false;
    if (!reset_state(err)) return false;

    // Warm mmap PLE safetensors files into Linux page cache *after* all VRAM weights are uploaded
    // using large 4 MiB sequential read()s (30x faster than 4 KiB mmap faults over virtio-9p).
    if (ple_layer >= 0 && layers[ple_layer].ple.cpu_mmap &&
        !(std::getenv("BLACKFOLD_XPU_PLE_NOWARM") && std::atoi(std::getenv("BLACKFOLD_XPU_PLE_NOWARM")) != 0)) {
      std::set<std::string> ple_files;
      std::ifstream idx_f(model_dir + "/model.safetensors.index.json");
      if (idx_f) {
        std::string line;
        while (std::getline(idx_f, line)) {
          if (line.find("ngram_embedding.shard_") == std::string::npos) continue;
          const size_t colon = line.find(':');
          if (colon == std::string::npos) continue;
          const size_t q1 = line.find('"', colon + 1);
          const size_t q2 = (q1 != std::string::npos) ? line.find('"', q1 + 1) : std::string::npos;
          if (q1 != std::string::npos && q2 != std::string::npos)
            ple_files.insert(model_dir + "/" + line.substr(q1 + 1, q2 - q1 - 1));
        }
      }
      const auto tw0 = Clock::now();
      std::vector<char> rbuf(4u << 20);
      uint64_t total_b = 0;
      for (const std::string& fpath : ple_files) {
        std::ifstream f(fpath, std::ios::binary);
        if (!f) continue;
        while (f) {
          f.read(rbuf.data(), static_cast<std::streamsize>(rbuf.size()));
          const std::streamsize got = f.gcount();
          if (got <= 0) break;
          total_b += static_cast<uint64_t>(got);
        }
        std::fprintf(stderr, "[xpu] PLE page-cache warmed %s (%.2f GB in %.1f s)\n",
                     fpath.c_str(), static_cast<double>(total_b) / 1e9, elapsed_ms(tw0) / 1000.0);
      }
      host_usm_bytes = total_b;
    }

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
    h_ple_emb = h_tok_out ? dev.alloc_host(r * ple_emb * 2, err) : Buffer();
    if (!h_ple_emb) return false;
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

  void cpu_ple_gather(const PleW& p, const int32_t* ngram, int rows) {
    auto* out = h_ple_emb.as<uint16_t>();
    const int heads = p.heads, hd = p.head_dim, max_n = p.max_n, n_shards = p.n_shards;
    const int64_t rps = p.rows_per_shard;
    const float gs = p.global_scale;
    for (int r = 0; r < rows; ++r) {
      for (int h = 0; h < heads; ++h) {
        int n = std::clamp(p.h_order[h], 1, max_n);
        uint64_t mix = 0;
        for (int i = 0; i < n; ++i) {
          mix ^= static_cast<uint64_t>(static_cast<int64_t>(ngram[r * max_n + i])) *
                 static_cast<uint64_t>(p.h_mult[i]);
        }
        const int64_t v = p.h_vsz[h];
        int64_t rem = static_cast<int64_t>(mix) % v;
        if (rem < 0) rem += v;
        const int64_t index = p.h_offs[h] + rem;
        const int64_t shard = index / rps, row = index - shard * rps;
        uint16_t* dst = out + (static_cast<size_t>(r) * heads + h) * hd;
        if (index < 0 || shard >= n_shards) {
          std::memset(dst, 0, static_cast<size_t>(hd) * 2);
          continue;
        }
        if (p.fp8) {
          const uint8_t* w = p.cpu_shard_w_ptr[shard] + static_cast<size_t>(row) * hd;
          for (int d = 0; d < hd; ++d) dst[d] = f32_to_bf16(e4m3_to_f32(w[d]) * gs);
        } else {
          const uint8_t* w = p.cpu_shard_w_ptr[shard] + static_cast<size_t>(row) * (hd / 2);
          const uint8_t* sc = p.cpu_shard_s_ptr[shard] + static_cast<size_t>(row) * (hd / 16);
          for (int d = 0; d < hd; ++d) {
            const uint8_t code = (w[d >> 1] >> ((d & 1) * 4)) & 15u;
            dst[d] = f32_to_bf16((fp4_to_f32(code) * e4m3_to_f32(sc[d >> 4])) * gs);
          }
        }
      }
    }
  }

  bool run_ple(const LayerW& lw, int rows, std::string& err) {
    const PleW& p = lw.ple;
    const int taps = static_cast<int>(cfg.ple_conv_kernel_size > 0 ? cfg.ple_conv_kernel_size : 4);
    const int dil = static_cast<int>(cfg.ngram_size > 0 ? cfg.ngram_size : 3);
    const int emb_dim = p.heads * p.head_dim;
    if (!p.cpu_gather) {
      if (p.fp8) {
        if (!K.ple_gather_fp8.launch(D2(p.heads, rows), D1(geom::kPleGatherWg), err, d_ngram, p.shard_w, p.shard_gs,
                                     p.mult, p.offs, p.vsz, p.order, w_emb, I(p.heads), I(p.head_dim), I(p.max_n),
                                     I(p.n_shards), L(p.rows_per_shard)))
          return false;
      } else {
        if (!K.ple_gather.launch(D2(p.heads, rows), D1(geom::kPleGatherWg), err, d_ngram, p.shard_w, p.shard_s,
                                 p.shard_gs, p.mult, p.offs, p.vsz, p.order, w_emb, I(p.heads), I(p.head_dim),
                                 I(p.max_n), I(p.n_shards), L(p.rows_per_shard)))
          return false;
      }
    }
    const bool dbg = std::getenv("BLACKFOLD_XPU_DEBUG") && std::atoi(std::getenv("BLACKFOLD_XPU_DEBUG")) != 0;
    if (dbg) dbg_bf16("ple w_emb", w_emb, static_cast<size_t>(rows) * emb_dim);
    XW key = p.key, val = p.val;
    if (key.k != emb_dim || val.k != emb_dim) return err = "PLE projection K does not match heads * head_dim", false;
    if (!gemv(key, w_emb, w_keys, rows, err) || !gemv(val, w_emb, w_vals, rows, err)) return false;
    if (dbg) {
      dbg_bf16("ple w_keys", w_keys, static_cast<size_t>(rows) * S * D);
      dbg_bf16("ple w_vals", w_vals, static_cast<size_t>(rows) * D);
    }
    if (!K.ple_gate.launch(D1(rows), D1(geom::kPleGateWg), err, w_keys, w_vals, d_h, p.nk, p.nq, w_gated, w_pss, eps, I(D), I(S)))
      return false;
    if (dbg) dbg_bf16("ple w_gated", w_gated, static_cast<size_t>(rows) * S * D);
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

  void dbg_bf16(const char* tag, void* dptr, size_t n) {
    std::string e;
    if (!dev.synchronize(e)) {
      std::fprintf(stderr, "[dbg] %s sync err: %s\n", tag, e.c_str());
      return;
    }
    Buffer h = dev.alloc_host(n * 2, e);
    if (!h || !dev.copy(h.ptr(), dptr, n * 2, e) || !dev.synchronize(e)) {
      std::fprintf(stderr, "[dbg] %s readback err: %s\n", tag, e.c_str());
      return;
    }
    const auto* p = h.as<uint16_t>();
    int nans = 0, infs = 0, zeros = 0;
    float mn = 1e30f, mx = -1e30f;
    for (size_t i = 0; i < n; ++i) {
      float v = bf16_to_f32(p[i]);
      if (std::isnan(v)) ++nans;
      else if (std::isinf(v)) ++infs;
      else {
        if (v == 0.0f) ++zeros;
        if (v < mn) mn = v;
        if (v > mx) mx = v;
      }
    }
    std::fprintf(stderr, "[dbg] %-18s n=%zu min=%.4g max=%.4g zeros=%d inf=%d nan=%d [%.4g,%.4g,%.4g]\n",
                 tag, n, mn, mx, zeros, infs, nans, bf16_to_f32(p[0]), bf16_to_f32(p[n > 1 ? 1 : 0]),
                 bf16_to_f32(p[n > 2 ? 2 : 0]));
  }

  // Enqueues the full 40-layer pass over `rows` tokens already staged in d_tokens / d_ngram.
  bool forward(int rows, bool compute_next, std::string& err) {
    const bool dbg = std::getenv("BLACKFOLD_XPU_DEBUG") && std::atoi(std::getenv("BLACKFOLD_XPU_DEBUG")) != 0;
    if (!K.embed.launch(D2(ceil_div(D, geom::kElemWg), rows), D1(geom::kElemWg), err, d_tokens, embed_w, d_h, I(rows), I(D), I(S), I(V)))
      return false;
    if (dbg) dbg_bf16("embed d_h", d_h, static_cast<size_t>(rows) * W);
    for (size_t i = 0; i < layers.size(); ++i) {
      const LayerW& lw = layers[i];
      if (lw.ple.present && !run_ple(lw, rows, err)) return false;
      if (dbg && lw.ple.present) dbg_bf16("ple d_h", d_h, static_cast<size_t>(rows) * W);
      if (!run_hc(lw.attn_hc, rows, err)) return false;
      if (dbg && i < 4) {
        char buf[32];
        std::snprintf(buf, sizeof buf, "L%zu attn_hc mix", i);
        dbg_bf16(buf, d_mixed, static_cast<size_t>(rows) * D);
      }
      if (!(lw.is_qsa ? run_qsa(static_cast<int>(i), lw, rows, err) : run_gdn(static_cast<int>(i), lw, rows, err))) return false;
      if (dbg && i < 4) {
        char buf[32];
        std::snprintf(buf, sizeof buf, "L%zu %s br", i, lw.is_qsa ? "qsa" : "gdn");
        dbg_bf16(buf, d_branch, static_cast<size_t>(rows) * D);
      }
      if (!writeback(rows, err)) return false;
      if (!run_hc(lw.mlp_hc, rows, err)) return false;
      if (!run_moe(lw, rows, err)) return false;
      if (dbg && i < 4) {
        char buf[32];
        std::snprintf(buf, sizeof buf, "L%zu moe br", i);
        dbg_bf16(buf, d_branch, static_cast<size_t>(rows) * D);
      }
      if (!writeback(rows, err)) return false;
      if (dbg && (i < 4 || i + 1 == layers.size())) {
        char buf[32];
        std::snprintf(buf, sizeof buf, "L%zu out d_h", i);
        dbg_bf16(buf, d_h, static_cast<size_t>(rows) * W);
      }
    }
    if (!compute_next) return true;
    if (rows > 1 && !dev.copy(d_h, off(d_h, static_cast<size_t>(rows - 1) * W * 2), static_cast<size_t>(W) * 2, err)) return false;
    if (!run_hc(readout_hc, 1, err)) return false;
    if (dbg) dbg_bf16("readout mix", d_mixed, static_cast<size_t>(D));
    if (!gemv(lm_head, d_mixed, d_logits, 1, err)) return false;
    if (dbg) dbg_bf16("lm_head logits", d_logits, static_cast<size_t>(V));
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
    if (ple_layer >= 0) {
      const PleW& p = layers[ple_layer].ple;
      if (p.cpu_gather) {
        cpu_ple_gather(p, hn, rows);
        if (!dev.copy(w_emb, h_ple_emb.ptr(), static_cast<size_t>(rows) * p.heads * p.head_dim * 2, err)) return false;
      } else {
        if (!dev.copy(d_ngram, hn, static_cast<size_t>(rows) * 12, err)) return false;
      }
    }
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

bool Qwen4Engine::has_vision() const { return false; }

bool Qwen4Engine::encode_image(const uint8_t* /*data*/, size_t /*len*/, EncodedImage& /*out*/, std::string& err) {
  err = "vision encoding is not yet supported on the XPU backend";
  return false;
}

bool Qwen4Engine::prefill_multimodal(const std::vector<uint32_t>& tokens,
                                     const std::vector<int32_t>& vis_slot_idx,
                                     const std::vector<uint16_t>& /*vis_embeds_bf16*/,
                                     const std::vector<int32_t>& /*mrope_pos_3d*/,
                                     int32_t /*post_prefill_rope_delta*/,
                                     uint32_t& next_token, std::string& err) {
  if (!vis_slot_idx.empty()) {
    err = "multimodal vision prefill is not yet supported on the XPU backend";
    return false;
  }
  return prefill(tokens, next_token, err);
}

bool Qwen4Engine::generate_greedy_multimodal(const std::vector<uint32_t>& prompt_tokens,
                                             const std::vector<int32_t>& vis_slot_idx,
                                             const std::vector<uint16_t>& /*vis_embeds_bf16*/,
                                             const std::vector<int32_t>& /*mrope_pos_3d*/,
                                             int32_t /*post_prefill_rope_delta*/,
                                             int max_new_tokens,
                                             const std::function<bool(uint32_t)>& on_token,
                                             std::vector<uint32_t>& generated, std::string& err) {
  if (!vis_slot_idx.empty()) {
    err = "multimodal vision generation is not yet supported on the XPU backend";
    return false;
  }
  return generate_greedy(prompt_tokens, max_new_tokens, on_token, generated, err);
}

}  // namespace bf
