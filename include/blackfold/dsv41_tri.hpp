#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <string>

#include "blackfold/dsv41_aot.hpp"
#include "blackfold/dsv41_config.hpp"
#include "blackfold/dsv41_ops.hpp"

#ifdef BLACKFOLD_HAS_CUDA
#include <cuda_runtime.h>
#endif

namespace bf::dsv41::tri {

constexpr size_t kHcBlocks = 40;
constexpr size_t kHcPfRb = 8;
constexpr size_t kDecodeRowsDefault = 16;
constexpr size_t kRowmm2Rows = 2;
constexpr size_t kRowmmRb = 16;
constexpr size_t kRowmmPartsMin = 1;
constexpr size_t kAttnSplits = 8;
constexpr size_t kIndexTile = 64;
constexpr size_t kTopkFusedMax = 4096;
constexpr int64_t kEveryVis = int64_t(1) << 40;
constexpr size_t kMarkovBn = 64;
constexpr size_t kMarkovSub = 4;
constexpr size_t kMarkovBc = 1024;
constexpr size_t kMarkovNp = 16;
constexpr size_t kGemmBn = 128;
constexpr float kHadScale = 0.08838834764831845f;

inline uint32_t u32(size_t v) { return static_cast<uint32_t>(v); }
inline uint32_t cdiv(size_t a, size_t b) { return u32((a + b - 1) / b); }
inline bool is_pow2(size_t n) { return n > 0 && (n & (n - 1)) == 0; }
inline size_t ceil_pow2(size_t n) {
  size_t p = 1;
  while (p < n) p <<= 1;
  return p;
}

struct Ctx {
  const Dsv41AotSet* set = nullptr;
  Stream stream = nullptr;
  bool pdl = true;
  size_t decode_rows = kDecodeRowsDefault;

  AotConst pdl_const() const { return AotConst::ci("PDL", pdl ? 1 : 0); }

  bool run(const char* fn, uint32_t gx, uint32_t gy, uint32_t gz, const AotArg* args, size_t na,
           const AotConst* consts, size_t nc, std::string& err) const {
    return set->run(stream, fn, gx, gy, gz, args, na, consts, nc, err);
  }
};

// ---------------- Basic row kernels (tri_basic.zig) ----------------

inline bool hc_pre(const Ctx& t, uint64_t h, uint64_t fn_w, uint64_t scale, uint64_t base,
                   uint64_t pre_in, uint64_t norm_w, float eps, float hc_eps, size_t iters,
                   uint64_t out, uint64_t pre_out, uint64_t post, uint64_t comb, uint64_t part,
                   size_t rows, size_t d, std::string& err) {
  AotArg a1[] = {AotArg::ptr("X", "*bf16", h), AotArg::ptr("FN", "*fp32", fn_w),
                 AotArg::ptr("PART", "*fp32", part)};
  AotConst c1[] = {AotConst::ci("WIDE", 4 * d), AotConst::ci("NB", kHcBlocks),
                   AotConst::ci("SUB", 128)};
  if (!t.run("_hc_partial", u32(rows), u32(kHcBlocks), 1, a1, 3, c1, 3, err)) return false;

  AotArg a2[] = {AotArg::ptr("X", "*bf16", h),         AotArg::ptr("PART", "*fp32", part),
                 AotArg::ptr("BASE", "*fp32", base),   AotArg::ptr("SCALE", "*fp32", scale),
                 AotArg::ptr("PRE_IN", "*fp32", pre_in), AotArg::ptr("NW", "*bf16", norm_w),
                 AotArg::ptr("OUT", "*bf16", out),     AotArg::ptr("PRE_OUT", "*fp32", pre_out),
                 AotArg::ptr("POST", "*fp32", post),   AotArg::ptr("COMB", "*fp32", comb),
                 AotArg::f32("eps", eps),              AotArg::f32("hc_eps", hc_eps)};
  AotConst c2[] = {AotConst::ci("D", d), AotConst::ci("NB", kHcBlocks),
                   AotConst::ci("ITERS", iters), AotConst::ci("BLOCK", 1024)};
  return t.run("_hc_finish", u32(rows), 1, 1, a2, 12, c2, 4, err);
}

inline bool hc_post(const Ctx& t, uint64_t gathered, uint64_t h, uint64_t post, uint64_t comb,
                    uint64_t out, size_t world, size_t rows, size_t d, std::string& err) {
  if (world != 2) {
    if (launch_hc_post_world(gathered, h, post, comb, out, world, rows, d, t.stream) != 0) {
      err = "launch_hc_post_world failed";
      return false;
    }
    return true;
  }
  AotArg a[] = {AotArg::ptr("G", "*fp32", gathered), AotArg::i32("RS", static_cast<int32_t>(rows * d)),
                AotArg::ptr("X", "*bf16", h),        AotArg::ptr("XOUT", "*bf16", out),
                AotArg::ptr("POST", "*fp32", post),  AotArg::ptr("COMB", "*fp32", comb)};
  AotConst c[] = {AotConst::ci("D", d), AotConst::ci("WORLD", world), AotConst::ci("BLOCK", 1024),
                  t.pdl_const()};
  return t.run("_hc_post", u32(rows), u32(d / 1024), 1, a, 6, c, 4, err);
}

inline bool rmsnorm(const Ctx& t, uint64_t x, size_t xs, uint64_t w, uint64_t out, size_t os,
                    float eps, size_t rows, size_t d, std::string& err) {
  AotArg a[] = {AotArg::ptr("X", "*bf16", x),     AotArg::i32("xs", static_cast<int32_t>(xs)),
                AotArg::ptr("W", "*bf16", w),     AotArg::ptr("OUT", "*bf16", out),
                AotArg::i32("os_", static_cast<int32_t>(os)), AotArg::f32("eps", eps)};
  AotConst c[] = {AotConst::ci("D", d), AotConst::ci("BLOCK", ceil_pow2(d)), t.pdl_const()};
  return t.run("_rmsnorm", u32(rows), 1, 1, a, 6, c, 3, err);
}

inline bool embed_init(const Ctx& t, uint64_t embed, uint64_t ids, uint64_t h, uint64_t pre,
                       size_t rows, size_t d, size_t hc, std::string& err) {
  AotArg a[] = {AotArg::ptr("EMB", "*bf16", embed), AotArg::ptr("IDS", "*i64", ids),
                AotArg::ptr("H", "*bf16", h),       AotArg::ptr("PRE", "*fp32", pre)};
  AotConst c[] = {AotConst::ci("D", d), AotConst::ci("HC", hc), AotConst::ci("BLOCK", 1024),
                  t.pdl_const()};
  return t.run("_embed_init", u32(rows), u32(d / 1024), 1, a, 4, c, 4, err);
}

inline bool tap(const Ctx& t, uint64_t h, uint64_t out, size_t os, size_t rows, size_t d,
                std::string& err) {
  AotArg a[] = {AotArg::ptr("H", "*bf16", h), AotArg::ptr("OUT", "*bf16", out),
                AotArg::i32("os_", static_cast<int32_t>(os))};
  AotConst c[] = {AotConst::ci("D", d), AotConst::ci("BLOCK", 1024), t.pdl_const()};
  return t.run("_tap", u32(rows), u32(d / 1024), 1, a, 3, c, 3, err);
}

inline bool collapse_norm(const Ctx& t, uint64_t h, uint64_t pre, uint64_t w, uint64_t out,
                          float eps, size_t rows, size_t d, std::string& err) {
  AotArg a[] = {AotArg::ptr("X", "*bf16", h),   AotArg::ptr("PRE", "*fp32", pre),
                AotArg::ptr("NW", "*bf16", w),  AotArg::ptr("OUT", "*bf16", out),
                AotArg::f32("eps", eps)};
  AotConst c[] = {AotConst::ci("D", d), AotConst::ci("BLOCK", 1024), t.pdl_const()};
  return t.run("_collapse_norm", u32(rows), 1, 1, a, 5, c, 3, err);
}

inline bool collapse(const Ctx& t, uint64_t h, uint64_t pre, uint64_t out, size_t rows, size_t d,
                     std::string& err) {
  AotArg a[] = {AotArg::ptr("X", "*bf16", h), AotArg::ptr("PRE", "*fp32", pre),
                AotArg::ptr("OUT", "*bf16", out)};
  AotConst c[] = {AotConst::ci("D", d), AotConst::ci("BLOCK", 1024)};
  return t.run("_collapse", u32(rows), u32(d / 1024), 1, a, 3, c, 2, err);
}

inline bool engram_gate(const Ctx& t, uint64_t h, uint64_t kv, uint64_t qk, uint64_t out, float eps,
                        size_t rows, size_t d, std::string& err) {
  AotArg a[] = {AotArg::ptr("H", "*bf16", h), AotArg::ptr("KV", "*bf16", kv),
                AotArg::ptr("QK", "*fp32", qk), AotArg::ptr("OUT", "*bf16", out),
                AotArg::f32("eps", eps)};
  AotConst c[] = {AotConst::ci("D", d), AotConst::ci("BLOCK", 1024), t.pdl_const()};
  return t.run("_engram_gate", u32(rows), 4, 1, a, 5, c, 3, err);
}

// ---------------- mHC decode & prompt fused mixes (tri_hc.zig) ----------------

struct Posted {
  uint64_t gathered = 0;
  size_t world = 2;
  uint64_t h_out = 0;
  bool active = false;
};

struct Sink {
  Stream s = nullptr;
  void* fork_event = nullptr;  // cudaEvent_t
  bool active = false;
};

inline size_t hc_rb_for(size_t rows) {
  static constexpr size_t tbl[8] = {1, 2, 3, 2, 3, 2, 4, 4};
  if (rows >= 1 && rows <= 8) return tbl[rows - 1];
  return (rows <= 12) ? 4 : 8;
}

inline Ctx sink_ctx(const Ctx& t, const Sink& sk) {
#ifdef BLACKFOLD_HAS_CUDA
  if (sk.fork_event && sk.s != t.stream) {
    cudaEventRecord(reinterpret_cast<cudaEvent_t>(sk.fork_event),
                    reinterpret_cast<cudaStream_t>(t.stream));
    cudaStreamWaitEvent(reinterpret_cast<cudaStream_t>(sk.s),
                        reinterpret_cast<cudaEvent_t>(sk.fork_event), 0);
  }
#endif
  Ctx st = t;
  st.stream = sk.s;
  st.pdl = false;
  return st;
}

inline bool hc_mix_part(const Ctx& t, uint64_t x, const Posted& ps, uint64_t post, uint64_t comb,
                        uint64_t fn_w, uint64_t part, size_t rows, size_t d, std::string& err) {
  const size_t rb = hc_rb_for(rows);
  const uint32_t gx = cdiv(rows, rb);
  if (ps.active && ps.world != 2) {
    if (launch_hc_post_world(ps.gathered, x, post, comb, ps.h_out, ps.world, rows, d, t.stream) !=
        0) {
      err = "launch_hc_post_world (hc_mix_part) failed";
      return false;
    }
    Posted no_ps{};
    return hc_mix_part(t, ps.h_out, no_ps, post, comb, fn_w, part, rows, d, err);
  }
  if (ps.active) {
    AotArg a[] = {AotArg::ptr("X", "*bf16", x),
                  AotArg::ptr("XO", "*bf16", ps.h_out),
                  AotArg::ptr("G", "*fp32", ps.gathered),
                  AotArg::i32("RS", static_cast<int32_t>(rows * d)),
                  AotArg::ptr("POST", "*fp32", post),
                  AotArg::ptr("COMB", "*fp32", comb),
                  AotArg::ptr("FN", "*fp32", fn_w),
                  AotArg::ptr("PART", "*fp32", part),
                  AotArg::i32("rows", static_cast<int32_t>(rows))};
    AotConst c[] = {AotConst::ci("WIDE", 4 * d), AotConst::ci("D", d),
                    AotConst::ci("NB", kHcBlocks), AotConst::ci("SUB", 128),
                    AotConst::ci("MB", 8),         AotConst::ci("RB", rb),
                    t.pdl_const(),                 AotConst::ci("WORLD", ps.world),
                    AotConst::ci("POSTED", 1),     AotConst::ci("XPF", 1)};
    return t.run("_hc_mix_part", gx, u32(kHcBlocks), 3, a, 9, c, 10, err);
  }
  AotArg a[] = {AotArg::ptr("X", "*bf16", x),    AotArg::ptr("XO", "*bf16", x),
                AotArg::ptr("G", "*bf16", x),    AotArg::i32("RS", 0),
                AotArg::ptr("POST", "*fp32", post), AotArg::ptr("COMB", "*fp32", comb),
                AotArg::ptr("FN", "*fp32", fn_w),   AotArg::ptr("PART", "*fp32", part),
                AotArg::i32("rows", static_cast<int32_t>(rows))};
  AotConst c[] = {AotConst::ci("WIDE", 4 * d), AotConst::ci("D", d),
                  AotConst::ci("NB", kHcBlocks), AotConst::ci("SUB", 128),
                  AotConst::ci("MB", 8),         AotConst::ci("RB", rb),
                  t.pdl_const(),                 AotConst::ci("WORLD", 1),
                  AotConst::ci("POSTED", 0),     AotConst::ci("XPF", 0)};
  return t.run("_hc_mix_part", gx, u32(kHcBlocks), 3, a, 9, c, 10, err);
}

inline bool hc_finish_split(const Ctx& t, uint64_t x, uint64_t part, uint64_t base, uint64_t scale,
                            uint64_t pre_in, uint64_t norm_w, uint64_t out, uint64_t pre_out,
                            uint64_t post, uint64_t comb, float eps, float hc_eps, size_t iters,
                            bool deferred, size_t rows, size_t d, std::string& err) {
  AotArg a[] = {AotArg::ptr("X", "*bf16", x),         AotArg::ptr("PART", "*fp32", part),
                AotArg::ptr("BASE", "*fp32", base),   AotArg::ptr("SCALE", "*fp32", scale),
                AotArg::ptr("PRE_IN", "*fp32", pre_in), AotArg::ptr("NW", "*bf16", norm_w),
                AotArg::ptr("OUT", "*bf16", out),     AotArg::ptr("PRE_OUT", "*fp32", pre_out),
                AotArg::ptr("POST", "*fp32", post),   AotArg::ptr("COMB", "*fp32", comb),
                AotArg::f32("eps", eps),              AotArg::f32("hc_eps", hc_eps),
                AotArg::ptr("S0", "*bf16", out),      AotArg::ptr("H0", "*bf16", out),
                AotArg::ptr("S1", "*bf16", out),      AotArg::ptr("H1", "*bf16", out),
                AotArg::ptr("S2", "*bf16", out),      AotArg::ptr("H2", "*bf16", out),
                AotArg::ptr("S3", "*bf16", out),      AotArg::ptr("H3", "*bf16", out)};
  AotConst c[] = {AotConst::ci("D", d),           AotConst::ci("NB", kHcBlocks),
                  AotConst::ci("ITERS", iters),   AotConst::ci("BLOCK", 1024),
                  AotConst::ci("NROT", 0),        AotConst::ci("RSPLIT", 1),
                  AotConst::ci("SINK", deferred ? 0 : 1), t.pdl_const()};
  return t.run("_hc_finish_s", u32(rows), deferred ? 1u : 2u, 1, a, 20, c, 8, err);
}

inline bool hc_sinkhorn(const Ctx& t, uint64_t part, uint64_t base, uint64_t scale,
                        uint64_t pre_out, uint64_t post, uint64_t comb, float eps, float hc_eps,
                        size_t iters, size_t rows, size_t d, std::string& err) {
  AotArg a[] = {AotArg::ptr("PART", "*fp32", part),   AotArg::ptr("BASE", "*fp32", base),
                AotArg::ptr("SCALE", "*fp32", scale), AotArg::ptr("PRE_OUT", "*fp32", pre_out),
                AotArg::ptr("POST", "*fp32", post),   AotArg::ptr("COMB", "*fp32", comb),
                AotArg::f32("eps", eps),              AotArg::f32("hc_eps", hc_eps)};
  AotConst c[] = {AotConst::ci("D", d), AotConst::ci("NB", kHcBlocks),
                  AotConst::ci("ITERS", iters)};
  return t.run("_hc_sinkhorn", u32(rows), 1, 1, a, 8, c, 3, err);
}

inline bool hc_pre2(const Ctx& t, uint64_t h, uint64_t fn_w, uint64_t scale, uint64_t base,
                    uint64_t pre_in, uint64_t norm_w, float eps, float hc_eps, size_t iters,
                    uint64_t out, uint64_t pre_out, uint64_t post, uint64_t comb, uint64_t part,
                    const Posted& ps, const Sink& sk, size_t rows, size_t d, uint64_t& src_out,
                    std::string& err) {
  const bool defer_on = (d % 1024 == 0);
  if (sk.active && ps.active && defer_on) {
    static const bool fused_dec_hc_norm_on = [] {
      const char* e = std::getenv("BLACKFOLD_DSV41_FUSED_DEC_HC_NORM");
      return !e || e[0] != '0';
    }();
    const bool use_fused_dec_hc_norm =
        fused_dec_hc_norm_on && (ps.world != 2) && (rows <= 64) && ((d & 7u) == 0) &&
        (d <= 8192) && ((ps.gathered & 15u) == 0) && ((h & 15u) == 0) && ((ps.h_out & 15u) == 0) &&
        ((norm_w & 15u) == 0) && ((out & 15u) == 0);
    if (use_fused_dec_hc_norm) {
      if (launch_hc_post_and_rmsnorm_bf16(ps.gathered, h, post, comb, ps.h_out, pre_in, norm_w,
                                          out, ps.world, eps, rows, d, t.stream) != 0) {
        err = "launch_hc_post_and_rmsnorm_bf16 (hc_pre2) failed";
        return false;
      }
    } else {
      if (ps.world != 2) {
        if (launch_hc_post_world(ps.gathered, h, post, comb, ps.h_out, ps.world, rows, d,
                                 t.stream) != 0) {
          err = "launch_hc_post_world (hc_pre2) failed";
          return false;
        }
      } else {
        AotArg a[] = {AotArg::ptr("X", "*bf16", h),
                      AotArg::ptr("XO", "*bf16", ps.h_out),
                      AotArg::ptr("G", "*fp32", ps.gathered),
                      AotArg::i32("RS", static_cast<int32_t>(rows * d)),
                      AotArg::ptr("POST", "*fp32", post),
                      AotArg::ptr("COMB", "*fp32", comb)};
        AotConst c[] = {AotConst::ci("WIDE", 4 * d), AotConst::ci("D", d),
                        AotConst::ci("KB", 4 * d / kHcBlocks), AotConst::ci("WORLD", ps.world),
                        t.pdl_const()};
        if (!t.run("_hc_post_only", u32(rows), u32(kHcBlocks), 1, a, 6, c, 5, err)) return false;
      }
      if (!hc_finish_split(t, ps.h_out, part, base, scale, pre_in, norm_w, out, pre_out, post,
                           comb, eps, hc_eps, iters, true, rows, d, err))
        return false;
    }
    Ctx st = sink_ctx(t, sk);
    Posted no_ps{};
    if (!hc_mix_part(st, ps.h_out, no_ps, post, comb, fn_w, part, rows, d, err)) return false;
    if (!hc_sinkhorn(st, part, base, scale, pre_out, post, comb, eps, hc_eps, iters, rows, d, err))
      return false;
    src_out = ps.h_out;
    return true;
  }
  if (!hc_mix_part(t, h, ps, post, comb, fn_w, part, rows, d, err)) return false;
  const uint64_t src = ps.active ? ps.h_out : h;
  if (defer_on) {
    if (sk.active) {
      Ctx st = sink_ctx(t, sk);
      if (!hc_sinkhorn(st, part, base, scale, pre_out, post, comb, eps, hc_eps, iters, rows, d,
                       err))
        return false;
    }
    if (!hc_finish_split(t, src, part, base, scale, pre_in, norm_w, out, pre_out, post, comb, eps,
                         hc_eps, iters, sk.active, rows, d, err))
      return false;
  } else {
    AotArg a[] = {AotArg::ptr("X", "*bf16", src),       AotArg::ptr("PART", "*fp32", part),
                  AotArg::ptr("BASE", "*fp32", base),   AotArg::ptr("SCALE", "*fp32", scale),
                  AotArg::ptr("PRE_IN", "*fp32", pre_in), AotArg::ptr("NW", "*bf16", norm_w),
                  AotArg::ptr("OUT", "*bf16", out),     AotArg::ptr("PRE_OUT", "*fp32", pre_out),
                  AotArg::ptr("POST", "*fp32", post),   AotArg::ptr("COMB", "*fp32", comb),
                  AotArg::f32("eps", eps),              AotArg::f32("hc_eps", hc_eps)};
    AotConst c[] = {AotConst::ci("D", d), AotConst::ci("NB", kHcBlocks),
                    AotConst::ci("ITERS", iters), AotConst::ci("BLOCK", 1024), t.pdl_const()};
    if (!t.run("_hc_finish_u", u32(rows), 1, 1, a, 12, c, 5, err)) return false;
  }
  src_out = src;
  return true;
}

inline bool hc_pre_pf(const Ctx& t, uint64_t h, uint64_t fn_w, uint64_t scale, uint64_t base,
                      uint64_t pre_in, uint64_t norm_w, float eps, float hc_eps, size_t iters,
                      uint64_t out, uint64_t pre_out, uint64_t post, uint64_t comb, uint64_t part,
                      const Posted& ps, size_t rows, size_t d, uint64_t& src_out,
                      std::string& err) {
  const size_t rb = std::max<size_t>(1, std::min(kHcPfRb, rows));
  const uint32_t gx = cdiv(rows, rb) * u32(kHcBlocks);
  if (ps.active && ps.world != 2) {
    if (launch_hc_post_world(ps.gathered, h, post, comb, ps.h_out, ps.world, rows, d, t.stream) !=
        0) {
      err = "launch_hc_post_world (hc_pre_pf) failed";
      return false;
    }
    src_out = ps.h_out;
    Posted no_ps{};
    if (!hc_mix_part(t, ps.h_out, no_ps, post, comb, fn_w, part, rows, d, err)) return false;
  } else if (ps.active) {
    AotArg a[] = {AotArg::ptr("X", "*bf16", h),
                  AotArg::ptr("XO", "*bf16", ps.h_out),
                  AotArg::ptr("G", "*fp32", ps.gathered),
                  AotArg::i32("RS", static_cast<int32_t>(rows * d)),
                  AotArg::ptr("POST", "*fp32", post),
                  AotArg::ptr("COMB", "*fp32", comb),
                  AotArg::ptr("FN", "*fp32", fn_w),
                  AotArg::ptr("PART", "*fp32", part),
                  AotArg::i32("rows", static_cast<int32_t>(rows))};
    AotConst c[] = {AotConst::ci("WIDE", 4 * d), AotConst::ci("D", d),
                    AotConst::ci("NB", kHcBlocks), AotConst::ci("SUB", 128),
                    AotConst::ci("MB", 8),         AotConst::ci("RB", rb),
                    AotConst::ci("WORLD", ps.world), AotConst::ci("POSTED", 1)};
    if (!t.run("_hc_mix_pf", gx, 1, 1, a, 9, c, 8, err)) return false;
    src_out = ps.h_out;
  } else {
    AotArg a[] = {AotArg::ptr("X", "*bf16", h),       AotArg::ptr("XO", "*bf16", h),
                  AotArg::ptr("G", "*bf16", h),       AotArg::i32("RS", 0),
                  AotArg::ptr("POST", "*fp32", part), AotArg::ptr("COMB", "*fp32", part),
                  AotArg::ptr("FN", "*fp32", fn_w),   AotArg::ptr("PART", "*fp32", part),
                  AotArg::i32("rows", static_cast<int32_t>(rows))};
    AotConst c[] = {AotConst::ci("WIDE", 4 * d), AotConst::ci("D", d),
                    AotConst::ci("NB", kHcBlocks), AotConst::ci("SUB", 128),
                    AotConst::ci("MB", 8),         AotConst::ci("RB", rb),
                    AotConst::ci("WORLD", 1),      AotConst::ci("POSTED", 0)};
    if (!t.run("_hc_mix_pf", gx, 1, 1, a, 9, c, 8, err)) return false;
    src_out = h;
  }
  AotArg af[] = {AotArg::ptr("X", "*bf16", src_out),    AotArg::ptr("PART", "*fp32", part),
                 AotArg::ptr("BASE", "*fp32", base),    AotArg::ptr("SCALE", "*fp32", scale),
                 AotArg::ptr("PRE_IN", "*fp32", pre_in), AotArg::ptr("NW", "*bf16", norm_w),
                 AotArg::ptr("OUT", "*bf16", out),      AotArg::ptr("PRE_OUT", "*fp32", pre_out),
                 AotArg::ptr("POST", "*fp32", post),    AotArg::ptr("COMB", "*fp32", comb),
                 AotArg::f32("eps", eps),               AotArg::f32("hc_eps", hc_eps)};
  AotConst cf[] = {AotConst::ci("D", d), AotConst::ci("NB", kHcBlocks),
                   AotConst::ci("ITERS", iters), AotConst::ci("BLOCK", 1024)};
  return t.run("_hc_finish", u32(rows), 1, 1, af, 12, cf, 4, err);
}

// ---------------- Norm, RoPE, RowMM, Route (tri_norm.zig) ----------------

struct NormRot {
  uint64_t suh = 0;
  uint64_t h = 0;
};

inline bool q_kv_norm(const Ctx& t, uint64_t x, size_t xs, uint64_t w, float eps,
                      const NormRot* rot, size_t nrot, uint64_t y, uint64_t wk, uint64_t cos,
                      uint64_t sin, uint64_t pos, uint64_t ring, size_t ring_rows, uint64_t slots,
                      bool quant, size_t rd, uint64_t out, uint64_t kout, size_t rows, size_t d,
                      size_t dk, std::string& err) {
  AotArg st[4] = {
      nrot > 0 ? AotArg::ptr("S0", "*fp16", rot[0].suh) : AotArg::ptr("S0", "*bf16", out),
      nrot > 0 ? AotArg::ptr("H0", "*fp16", rot[0].h) : AotArg::ptr("H0", "*bf16", out),
      nrot > 1 ? AotArg::ptr("S1", "*fp16", rot[1].suh) : AotArg::ptr("S1", "*bf16", out),
      nrot > 1 ? AotArg::ptr("H1", "*fp16", rot[1].h) : AotArg::ptr("H1", "*bf16", out)};
  const bool split = nrot > 0;
  const size_t progs = 2 + (split ? nrot : 0);
  AotArg a[] = {AotArg::ptr("X", "*bf16", x),
                AotArg::i32("xs", static_cast<int32_t>(xs)),
                AotArg::ptr("W", "*bf16", w),
                AotArg::ptr("OUT", "*bf16", out),
                AotArg::i32("os_", static_cast<int32_t>(d)),
                AotArg::f32("eps", eps),
                st[0], st[1], st[2], st[3],
                AotArg::ptr("Y", "*bf16", y),
                AotArg::ptr("WK", "*bf16", wk),
                AotArg::ptr("COS", "*fp32", cos),
                AotArg::ptr("SIN", "*fp32", sin),
                AotArg::ptr("POS", "*i64", pos),
                AotArg::ptr("KOUT", "*bf16", kout),
                AotArg::ptr("RING", "*bf16", ring),
                AotArg::ptr("SLOT_OF", "*i64", slots),
                AotArg::i32("ring_size", static_cast<int32_t>(ring_rows))};
  AotConst c[] = {AotConst::ci("QUANT", quant ? 1 : 0),
                  AotConst::ci("D", d),
                  AotConst::ci("BLOCK", ceil_pow2(d)),
                  AotConst::ci("NROT", nrot),
                  AotConst::ci("DK", dk),
                  AotConst::ci("RD", rd),
                  t.pdl_const(),
                  AotConst::ci("SPLIT", split ? 1 : 0)};
  return t.run("_q_kv_norm", u32(rows), u32(progs), 1, a, 19, c, 8, err);
}

inline bool rmsnorm_rot(const Ctx& t, uint64_t x, size_t xs, uint64_t w, float eps,
                        const NormRot* rot, size_t nrot, uint64_t out, size_t os, size_t rows,
                        size_t d, std::string& err) {
  AotArg st[4] = {
      nrot > 0 ? AotArg::ptr("S0", "*fp16", rot[0].suh) : AotArg::ptr("S0", "*bf16", out),
      nrot > 0 ? AotArg::ptr("H0", "*fp16", rot[0].h) : AotArg::ptr("H0", "*bf16", out),
      nrot > 1 ? AotArg::ptr("S1", "*fp16", rot[1].suh) : AotArg::ptr("S1", "*bf16", out),
      nrot > 1 ? AotArg::ptr("H1", "*fp16", rot[1].h) : AotArg::ptr("H1", "*bf16", out)};
  AotArg a[] = {AotArg::ptr("X", "*bf16", x),
                AotArg::i32("xs", static_cast<int32_t>(xs)),
                AotArg::ptr("W", "*bf16", w),
                AotArg::ptr("OUT", "*bf16", out),
                AotArg::i32("os_", static_cast<int32_t>(os)),
                AotArg::f32("eps", eps),
                st[0], st[1], st[2], st[3]};
  AotConst c[] = {AotConst::ci("D", d), AotConst::ci("BLOCK", ceil_pow2(d)),
                  AotConst::ci("NROT", nrot), t.pdl_const()};
  return t.run("_rmsnorm_rot", u32(rows), 1, 1, a, 10, c, 4, err);
}

inline bool kv_norm_rope(const Ctx& t, uint64_t y, uint64_t w, uint64_t cos, uint64_t sin,
                         uint64_t pos, uint64_t ring, size_t ring_rows, uint64_t slots, float eps,
                         bool quant, size_t rd, uint64_t out, size_t rows, size_t d,
                         std::string& err) {
  AotArg a[] = {AotArg::ptr("Y", "*bf16", y),
                AotArg::ptr("W", "*bf16", w),
                AotArg::ptr("COS", "*fp32", cos),
                AotArg::ptr("SIN", "*fp32", sin),
                AotArg::ptr("POS", "*i64", pos),
                AotArg::ptr("OUT", "*bf16", out),
                AotArg::ptr("RING", "*bf16", ring),
                AotArg::ptr("SLOT_OF", "*i64", slots),
                AotArg::i32("ring_size", static_cast<int32_t>(ring_rows)),
                AotArg::f32("eps", eps)};
  AotConst c[] = {AotConst::ci("QUANT", quant ? 1 : 0), AotConst::ci("D", d),
                  AotConst::ci("RD", rd), t.pdl_const()};
  return t.run("_kv_norm_rope", u32(rows), 1, 1, a, 10, c, 4, err);
}

inline bool rope_heads(const Ctx& t, uint64_t x, uint64_t cos, uint64_t sin, uint64_t pos,
                       size_t rd, bool inverse, size_t rows, size_t h, size_t hd,
                       std::string& err, size_t h_stride = 0) {
  const size_t hb = std::min<size_t>(h, 16);
  const size_t hk = (h_stride > 0) ? h_stride : h;
  AotArg a[] = {AotArg::ptr("X", "*bf16", x), AotArg::ptr("COS", "*fp32", cos),
                AotArg::ptr("SIN", "*fp32", sin), AotArg::ptr("POS", "*i64", pos)};
  AotConst c[] = {AotConst::ci("H", hk),  AotConst::ci("HD", hd), AotConst::ci("RD", rd),
                  AotConst::ci("INV", inverse ? 1 : 0), AotConst::ci("HB", hb), t.pdl_const()};
  return t.run("_rope_heads", u32(rows), u32(h / hb), 1, a, 4, c, 6, err);
}

inline bool rowmm(const Ctx& t, uint64_t x, size_t xs, uint64_t w, uint64_t out, size_t rows,
                  size_t k, size_t n, std::string& err) {
  AotArg a[] = {AotArg::ptr("X", "*bf16", x), AotArg::i32("xs", static_cast<int32_t>(xs)),
                AotArg::ptr("W", "*fp16", w), AotArg::ptr("OUT", "*fp32", out)};
  AotConst c[] = {AotConst::ci("K", k), AotConst::ci("N", n), AotConst::ci("BN", 8),
                  AotConst::ci("BK", 256), t.pdl_const()};
  return t.run("_rowmm", u32(rows), cdiv(n, 8), 1, a, 4, c, 5, err);
}

inline bool rowmm2(const Ctx& t, uint64_t x, size_t xs, uint64_t w, uint64_t out, size_t rows,
                   size_t k, size_t n, std::string& err) {
  const size_t bn = (n > 64) ? 4 : 1;
  if (rows > kRowmm2Rows && kRowmmRb > 0 && k % 256 == 0 && rows <= t.decode_rows) {
    const size_t rb = std::min(kRowmmRb, rows);
    AotArg a[] = {AotArg::ptr("X", "*bf16", x), AotArg::i32("xs", static_cast<int32_t>(xs)),
                  AotArg::ptr("W", "*fp16", w), AotArg::ptr("OUT", "*fp32", out),
                  AotArg::f32("scale", 1.0f),   AotArg::i32("rows", static_cast<int32_t>(rows))};
    AotConst c[] = {AotConst::ci("K", k),   AotConst::ci("N", n),   AotConst::ci("BN", bn),
                    AotConst::ci("BK", 256), AotConst::ci("RB", rb), t.pdl_const(),
                    AotConst::ci("WTS", 0)};
    return t.run("_rowmm2r", cdiv(rows, rb), cdiv(n, bn), 1, a, 6, c, 7, err);
  }
  if (rows > kRowmm2Rows || k % 256 != 0) return rowmm(t, x, xs, w, out, rows, k, n, err);
  AotArg a[] = {AotArg::ptr("X", "*bf16", x), AotArg::i32("xs", static_cast<int32_t>(xs)),
                AotArg::ptr("W", "*fp16", w), AotArg::ptr("OUT", "*fp32", out),
                AotArg::f32("scale", 1.0f)};
  AotConst c[] = {AotConst::ci("K", k),   AotConst::ci("N", n),   AotConst::ci("BN", bn),
                  AotConst::ci("BK", 256), t.pdl_const(),         AotConst::ci("WTS", 0)};
  return t.run("_rowmm2", u32(rows), cdiv(n, bn), 1, a, 5, c, 6, err);
}

inline bool rowmm_wts(const Ctx& t, uint64_t x, size_t xs, uint64_t w, float scale, uint64_t out,
                      size_t rows, size_t k, size_t n, std::string& err) {
  const size_t bn = (n > 64) ? 4 : 1;
  AotArg a[] = {AotArg::ptr("X", "*bf16", x), AotArg::i32("xs", static_cast<int32_t>(xs)),
                AotArg::ptr("W", "*fp16", w), AotArg::ptr("OUT", "*bf16", out),
                AotArg::f32("scale", scale)};
  AotConst c[] = {AotConst::ci("K", k),   AotConst::ci("N", n),   AotConst::ci("BN", bn),
                  AotConst::ci("BK", 256), t.pdl_const(),         AotConst::ci("WTS", 1)};
  return t.run("_rowmm2", u32(rows), cdiv(n, bn), 1, a, 5, c, 6, err);
}

inline bool rowmm_gate(const Ctx& t, uint64_t x, size_t xs, uint64_t w, uint64_t out, size_t rows,
                       size_t k, size_t n, size_t& kc_out, std::string& err) {
  const size_t bn = (rows <= 6) ? 16 : 8;
  const size_t cpg = 1;
  const size_t kc = k / 256;
  if (!(kRowmmPartsMin <= rows && rows <= t.decode_rows && k % 256 == 0 && kc % cpg == 0 &&
        n >= 32)) {
    kc_out = 0;
    return rowmm2(t, x, xs, w, out, rows, k, n, err);
  }
  AotArg a[] = {AotArg::ptr("X", "*bf16", x), AotArg::i32("xs", static_cast<int32_t>(xs)),
                AotArg::ptr("W", "*fp16", w), AotArg::ptr("S", "*fp32", out),
                AotArg::i32("rows", static_cast<int32_t>(rows))};
  AotConst c[] = {AotConst::ci("K", k),   AotConst::ci("N", n),     AotConst::ci("BN", bn),
                  AotConst::ci("BK", 256), AotConst::ci("CPG", cpg), AotConst::ci("RB", rows),
                  t.pdl_const()};
  if (!t.run("_rowmm_parts", cdiv(n, bn), u32(kc / cpg), 1, a, 5, c, 7, err)) return false;
  kc_out = kc;
  return true;
}

inline bool route(const Ctx& t, uint64_t logits, size_t kc, uint64_t bias, size_t topk, float scale,
                  size_t shared_id, uint64_t pick, uint64_t wts, size_t rows, size_t ne,
                  size_t slots, std::string& err) {
  if (kc > 0) {
    AotArg a[] = {AotArg::ptr("S", "*fp32", logits),
                  AotArg::ptr("BIAS", "*fp32", bias),
                  AotArg::ptr("PICK", "*i32", pick),
                  AotArg::ptr("WTS", "*fp32", wts),
                  AotArg::f32("scale", scale),
                  AotArg::i32("shared_id", static_cast<int32_t>(shared_id))};
    AotConst c[] = {AotConst::ci("NE", ne),       AotConst::ci("NB", ceil_pow2(ne)),
                    AotConst::ci("TOPK", topk),   AotConst::ci("SLOTS", slots),
                    AotConst::ci("SP", ceil_pow2(slots)), AotConst::ci("KC", kc), t.pdl_const()};
    return t.run("_route_parts", u32(rows), 1, 1, a, 6, c, 7, err);
  }
  AotArg a[] = {AotArg::ptr("L", "*fp32", logits),
                AotArg::ptr("BIAS", "*fp32", bias),
                AotArg::ptr("PICK", "*i32", pick),
                AotArg::ptr("WTS", "*fp32", wts),
                AotArg::f32("scale", scale),
                AotArg::i32("shared_id", static_cast<int32_t>(shared_id))};
  AotConst c[] = {AotConst::ci("NE", ne),       AotConst::ci("NB", ceil_pow2(ne)),
                  AotConst::ci("TOPK", topk),   AotConst::ci("SLOTS", slots),
                  AotConst::ci("SP", ceil_pow2(slots)), t.pdl_const()};
  return t.run("_route", u32(rows), 1, 1, a, 6, c, 6, err);
}

// ---------------- Sparse attention & FP4 (tri_attn.zig) ----------------

struct AttnComp {
  enum class Kind { None, Bf16, Fp4 } kind = Kind::None;
  uint64_t codes = 0;
  uint64_t scales = 0;
};

struct AttnRot {
  uint64_t cos = 0;
  uint64_t sin = 0;
  size_t rd = 0;
  uint64_t suh = 0;
  uint64_t xh = 0;
  size_t gh = 0;
  bool active = false;
};

struct AttnParams {
  uint64_t q = 0;
  uint64_t out = 0;
  size_t rows = 0;
  size_t h = 0;
  size_t h_stride = 0;  // if > 0, Q/O/PM/PL/PO use h_stride heads while computing only h heads
  size_t hd = 0;
  uint64_t sink = 0;
  uint64_t wsrc = 0;
  size_t wsrc_rows = 0;
  uint64_t wlo = 0;
  bool ring = false;
  AttnComp comp;
  uint64_t idx = 0;
  size_t n_idx = 0;
  uint64_t pos = 0;
  float scale = 0.044194173f;
  size_t window = 128;
  uint64_t wbase = 0;
  uint64_t cbase = 0;
  bool has_base = false;
  size_t ring_rows = 0;
  AttnRot rot;
  uint64_t pm = 0, pl = 0, po = 0;
  bool one_split = false;
};

inline bool sparse_attn(const Ctx& t, const AttnParams& a, std::string& err) {
  constexpr size_t hb = 16;
  constexpr size_t bn = 32;
  const bool has = (a.comp.kind != AttnComp::Kind::None) && (a.n_idx > 0);
  const bool pack = has && (a.comp.kind == AttnComp::Kind::Fp4);
  const uint64_t codes = has ? a.comp.codes : a.wsrc;
  const uint64_t csc = pack ? a.comp.scales : a.wsrc;
  const char* ct = pack ? "*u8" : "*bf16";
  size_t n_idx = has ? a.n_idx : 0;
  const size_t sp = (a.rows <= t.decode_rows && !a.one_split) ? kAttnSplits : 1;
  const size_t groups = a.h / hb;
  const bool final_pass = (sp == 1);
  size_t picks = has ? cdiv(n_idx, bn) : 0;
  if (final_pass && picks > 0) {
    n_idx = ((n_idx + 15) / 16) * 16;
    picks = ceil_pow2(picks);
  }
  const size_t nblk = a.window / bn + picks;
  const size_t ring_size = a.ring ? (a.ring_rows ? a.ring_rows : a.wsrc_rows) : 16;
  const uint64_t pm = final_pass ? a.out : a.pm;
  const uint64_t pl = final_pass ? a.out : a.pl;
  const uint64_t po = final_pass ? a.out : a.po;
  const char* pt = final_pass ? "*bf16" : "*fp32";
  const uint64_t rbase = a.has_base ? a.wbase : a.pos;
  const uint64_t cbase = a.has_base ? (a.cbase ? a.cbase : a.wbase) : a.pos;
  const bool wpf = a.ring && !final_pass;

  AotArg args[] = {AotArg::ptr("Q", "*bf16", a.q),
                   AotArg::ptr("WSRC", "*bf16", a.wsrc),
                   AotArg::ptr("WLO", "*i64", a.wlo),
                   AotArg::ptr("COMP", ct, codes),
                   AotArg::ptr("CSC", ct, csc),
                   AotArg::ptr("IDX", "*i64", has ? a.idx : a.pos),
                   AotArg::ptr("POS", "*i64", a.pos),
                   AotArg::ptr("PM", pt, pm),
                   AotArg::ptr("PL", pt, pl),
                   AotArg::ptr("PO", pt, po),
                   AotArg::ptr("SINK", "*fp32", a.sink),
                   AotArg::ptr("OUT", "*bf16", a.out),
                   AotArg::f32("scale", a.scale),
                   AotArg::ptr("RBASE", "*i64", rbase),
                   AotArg::ptr("CBASE", "*i64", cbase),
                   AotArg::i32("ring_size", static_cast<int32_t>(ring_size)),
                   AotArg::i32("n_idx", static_cast<int32_t>(n_idx))};
  const size_t h_kern = (a.h_stride > 0) ? a.h_stride : a.h;
  AotConst consts[] = {AotConst::ci("H", h_kern),
                       AotConst::ci("HD", a.hd),
                       AotConst::ci("HB", hb),
                       AotConst::ci("WIN", a.window),
                       AotConst::ci("BN", bn),
                       AotConst::ci("RING", a.ring ? 1 : 0),
                       AotConst::ci("HAS_COMP", has ? 1 : 0),
                       AotConst::ci("PACKED", pack ? 1 : 0),
                       AotConst::ci("SPLITS", sp),
                       AotConst::ci("NBLK", nblk),
                       AotConst::ci("FINAL", final_pass ? 1 : 0),
                       AotConst::ci("HAS_BASE", a.has_base ? 1 : 0),
                       t.pdl_const(),
                       AotConst::ci("WPF", wpf ? 1 : 0)};
  if (!t.run("_sparse_attn_part", u32(a.rows), u32(groups), u32(sp), args, 17, consts, 14, err))
    return false;
  if (final_pass) return true;

  if (a.rot.active) {
    const char* merge_fn = is_pow2(a.hd) ? "_sparse_attn_merge_rot2" : "_sparse_attn_merge_rot";
    const bool discard = (a.hd % 32 == 0) && is_pow2(sp * (a.hd / 32));
    AotArg ma[] = {AotArg::ptr("PM", "*fp32", pm),
                   AotArg::ptr("PL", "*fp32", pl),
                   AotArg::ptr("PO", "*fp32", po),
                   AotArg::ptr("SINK", "*fp32", a.sink),
                   AotArg::ptr("OUT", "*bf16", a.out),
                   AotArg::ptr("COS", "*fp32", a.rot.cos),
                   AotArg::ptr("SIN", "*fp32", a.rot.sin),
                   AotArg::ptr("POS", "*i64", a.pos),
                   AotArg::ptr("SUH", "*fp16", a.rot.suh),
                   AotArg::ptr("XH", "*fp16", a.rot.xh),
                   AotArg::i32("rows", static_cast<int32_t>(a.rows))};
    AotConst mc[] = {AotConst::ci("H", h_kern),
                     AotConst::ci("HD", a.hd),
                     AotConst::ci("HB", hb),
                     AotConst::ci("SPLITS", sp),
                     AotConst::ci("RD", a.rot.rd),
                     AotConst::ci("GH", a.rot.gh),
                     AotConst::ci("DISCARD", discard ? 1 : 0),
                     t.pdl_const()};
    return t.run(merge_fn, u32(a.rows), u32(a.h), 1, ma, 11, mc, 8, err);
  }
  AotArg ma[] = {AotArg::ptr("PM", "*fp32", pm),   AotArg::ptr("PL", "*fp32", pl),
                 AotArg::ptr("PO", "*fp32", po),   AotArg::ptr("SINK", "*fp32", a.sink),
                 AotArg::ptr("OUT", "*bf16", a.out)};
  AotConst mc[] = {AotConst::ci("H", h_kern), AotConst::ci("HD", a.hd), AotConst::ci("HB", hb),
                   AotConst::ci("SPLITS", sp), t.pdl_const()};
  return t.run("_sparse_attn_merge", u32(a.rows), u32(groups), 1, ma, 5, mc, 5, err);
}

inline bool fp4_store(const Ctx& t, uint64_t x, size_t xs, uint64_t codes, uint64_t scales,
                      uint64_t rows_idx, size_t n, size_t d, size_t block, bool e4m3,
                      std::string& err) {
  AotArg a[] = {AotArg::ptr("X", "*bf16", x),
                AotArg::i32("xs", static_cast<int32_t>(xs)),
                AotArg::ptr("CODES", "*u8", codes),
                AotArg::ptr("SCALES", "*u8", scales),
                AotArg::ptr("ROWS", "*i64", rows_idx)};
  AotConst c[] = {AotConst::ci("D", d), AotConst::ci("BLOCK", block),
                  AotConst::ci("E4M3", e4m3 ? 1 : 0), t.pdl_const()};
  return t.run("_fp4_store", u32(n), 1, 1, a, 5, c, 4, err);
}

inline bool fp4_qd_p2(const Ctx& t, uint64_t x, uint64_t out, size_t numel, std::string& err) {
  const size_t nblk = numel / 32;
  constexpr size_t blks = 32;
  AotArg a[] = {AotArg::ptr("X", "*bf16", x), AotArg::ptr("OUT", "*bf16", out),
                AotArg::i32("nblk", static_cast<int32_t>(nblk))};
  AotConst c[] = {AotConst::ci("BLKS", blks), t.pdl_const()};
  return t.run("_fp4qd_p2", cdiv(nblk, blks), 1, 1, a, 3, c, 2, err);
}

// ---------------- Indexer & TopK (tri_index.zig) ----------------

inline bool prunes(size_t n, size_t k) {
  return k > 0 && n > kTopkFusedMax && cdiv(n, kIndexTile) > k;
}

inline bool index_score(const Ctx& t, uint64_t q, uint64_t k_codes, uint64_t k_scales, uint64_t w,
                        uint64_t vis, size_t n, uint64_t out, uint64_t base, bool has_base,
                        bool keys, uint64_t tmax, bool has_tmax, bool rowwise, size_t rows,
                        size_t ih, size_t id, std::string& err) {
  const uint32_t nt = cdiv(n, kIndexTile);
  const char* ot = keys ? "*i64" : "*fp32";
  AotArg tm = AotArg::ptr("TMAX", has_tmax ? "*i64" : ot, has_tmax ? tmax : out);
  if (rows <= t.decode_rows || rowwise) {
    AotArg a[] = {AotArg::ptr("Q", "*bf16", q),
                  AotArg::ptr("K", "*u8", k_codes),
                  AotArg::ptr("KS", "*u8", k_scales),
                  AotArg::ptr("Wt", "*bf16", w),
                  AotArg::ptr("VIS", "*i64", vis),
                  AotArg::ptr("OUT", ot, out),
                  AotArg::i32("n", static_cast<int32_t>(n)),
                  AotArg::ptr("KB", "*i64", has_base ? base : vis),
                  AotArg::ptr("CAND", "*i64", vis),
                  AotArg::i32("cs", 0),
                  tm,
                  AotArg::i32("nt", static_cast<int32_t>(nt))};
    AotConst c[] = {AotConst::ci("IH", ih),
                    AotConst::ci("ID", id),
                    AotConst::ci("BN", kIndexTile),
                    AotConst::ci("PACKED", 1),
                    AotConst::ci("HAS_BASE", has_base ? 1 : 0),
                    t.pdl_const(),
                    AotConst::ci("HAS_CAND", 0),
                    AotConst::ci("CB", 8),
                    AotConst::ci("KEYS", keys ? 1 : 0),
                    AotConst::ci("HAS_TMAX", (has_tmax && keys) ? 1 : 0),
                    AotConst::ci("SKIP_DEAD", 1),
                    AotConst::ci("DEAD_PAD", 0)};
    return t.run("_index_score", u32(rows), nt, 1, a, 12, c, 12, err);
  }
  AotArg a[] = {AotArg::ptr("Q", "*bf16", q),
                AotArg::ptr("K", "*u8", k_codes),
                AotArg::ptr("KS", "*u8", k_scales),
                AotArg::ptr("Wt", "*bf16", w),
                AotArg::ptr("VIS", "*i64", vis),
                AotArg::ptr("OUT", ot, out),
                AotArg::i32("n", static_cast<int32_t>(n)),
                AotArg::i32("rows", static_cast<int32_t>(rows)),
                tm,
                AotArg::i32("nt", static_cast<int32_t>(nt))};
  AotConst c[] = {AotConst::ci("IH", ih),
                  AotConst::ci("ID", id),
                  AotConst::ci("BN", kIndexTile),
                  AotConst::ci("RB", 1),
                  AotConst::ci("PACKED", 1),
                  AotConst::ci("KEYS", keys ? 1 : 0),
                  AotConst::ci("HAS_TMAX", (has_tmax && keys) ? 1 : 0),
                  AotConst::ci("TREE", 1)};
  return t.run("_index_score_rows", u32(rows), nt, 1, a, 10, c, 8, err);
}

inline bool index_keys(const Ctx& t, uint64_t q, uint64_t k_codes, uint64_t k_scales, uint64_t w,
                       uint64_t vis, size_t n, uint64_t base, bool has_base, uint64_t cand_mask,
                       size_t cand_stride, bool has_cand, size_t cand_block, uint64_t tmax,
                       bool has_tmax, size_t pruned_k, uint64_t out, size_t rows, size_t ih,
                       size_t id, std::string& err) {
  const uint32_t nt = cdiv(n, kIndexTile);
  AotArg cv = has_cand ? AotArg::ptr("CAND", "*u8", cand_mask) : AotArg::ptr("CAND", "*i64", vis);
  AotArg a[] = {AotArg::ptr("Q", "*bf16", q),
                AotArg::ptr("K", "*u8", k_codes),
                AotArg::ptr("KS", "*u8", k_scales),
                AotArg::ptr("Wt", "*bf16", w),
                AotArg::ptr("VIS", "*i64", vis),
                AotArg::ptr("OUT", "*i64", out),
                AotArg::i32("n", static_cast<int32_t>(n)),
                AotArg::ptr("KB", "*i64", has_base ? base : vis),
                cv,
                AotArg::i32("cs", static_cast<int32_t>(has_cand ? cand_stride : 0)),
                AotArg::ptr("TMAX", "*i64", has_tmax ? tmax : out),
                AotArg::i32("nt", static_cast<int32_t>(nt))};
  const bool dead_pad = has_tmax && prunes(n, pruned_k);
  AotConst c[] = {AotConst::ci("IH", ih),
                  AotConst::ci("ID", id),
                  AotConst::ci("BN", kIndexTile),
                  AotConst::ci("PACKED", 1),
                  AotConst::ci("HAS_BASE", has_base ? 1 : 0),
                  t.pdl_const(),
                  AotConst::ci("HAS_CAND", has_cand ? 1 : 0),
                  AotConst::ci("CB", cand_block),
                  AotConst::ci("KEYS", 1),
                  AotConst::ci("HAS_TMAX", has_tmax ? 1 : 0),
                  AotConst::ci("SKIP_DEAD", 1),
                  AotConst::ci("DEAD_PAD", dead_pad ? 1 : 0)};
  return t.run("_index_score", u32(rows), nt, 1, a, 12, c, 12, err);
}

inline bool index_keys_cand(const Ctx& t, uint64_t q, uint64_t k_codes, uint64_t k_scales,
                            uint64_t w, uint64_t vis, size_t n, uint64_t cblk, size_t cbs,
                            size_t nblk, size_t cand_block, uint64_t base, bool has_base,
                            uint64_t out, size_t rows, size_t ih, size_t id, std::string& err) {
  const size_t nout = nblk * cand_block;
  AotArg a[] = {AotArg::ptr("Q", "*bf16", q),
                AotArg::ptr("K", "*u8", k_codes),
                AotArg::ptr("KS", "*u8", k_scales),
                AotArg::ptr("Wt", "*bf16", w),
                AotArg::ptr("VIS", "*i64", vis),
                AotArg::ptr("OUT", "*i64", out),
                AotArg::i32("n", static_cast<int32_t>(n)),
                AotArg::i32("nout", static_cast<int32_t>(nout)),
                AotArg::ptr("KB", "*i64", has_base ? base : vis),
                AotArg::ptr("CBLK", "*i32", cblk),
                AotArg::i32("cbs", static_cast<int32_t>(cbs))};
  AotConst c[] = {AotConst::ci("IH", ih),
                  AotConst::ci("ID", id),
                  AotConst::ci("BN", kIndexTile),
                  AotConst::ci("PACKED", 1),
                  AotConst::ci("HAS_BASE", has_base ? 1 : 0),
                  AotConst::ci("CB", cand_block),
                  t.pdl_const()};
  return t.run("_index_score_cand", u32(rows), cdiv(nout, kIndexTile), 1, a, 11, c, 7, err);
}

template <typename TopkFn>
inline bool topk_select(const Ctx& t, uint64_t keys, size_t ks, size_t k, uint64_t vis,
                        uint64_t out, uint64_t top_buf, TopkFn&& topk_fn, size_t rows, size_t n,
                        std::string& err) {
  if (is_pow2(n) && is_pow2(k) && k <= n && n <= kTopkFusedMax && (ks == n || rows <= 1)) {
    AotArg a[] = {AotArg::ptr("KEYS", "*i64", keys), AotArg::ptr("VIS", "*i64", vis),
                  AotArg::ptr("OUT", "*i64", out)};
    AotConst c[] = {AotConst::ci("N", n), AotConst::ci("KK", k), t.pdl_const()};
    std::string sel_err;
    if (t.run("_topk_sel", u32(rows), 1, 1, a, 3, c, 3, sel_err)) return true;
  }
  if (!topk_fn(keys, ks, rows, n, k, top_buf)) {
    err = "topk_i64 failed";
    return false;
  }
  AotArg a[] = {AotArg::ptr("TOP", "*i64", top_buf), AotArg::ptr("VIS", "*i64", vis),
                AotArg::ptr("OUT", "*i64", out)};
  AotConst c[] = {AotConst::ci("KK", k), t.pdl_const()};
  return t.run("_topk_finish", u32(rows), 1, 1, a, 3, c, 2, err);
}

struct PrunedBufs {
  uint64_t tpos = 0;
  uint64_t cand = 0;
  uint64_t every = 0;
};

template <typename TopkFn>
inline bool topk_select_pruned(const Ctx& t, uint64_t keys, size_t ks, uint64_t tmax, size_t k,
                               uint64_t vis, uint64_t out, const PrunedBufs& bufs, uint64_t top_buf,
                               TopkFn&& topk_fn, size_t rows, size_t n, std::string& err) {
  if (!prunes(n, k))
    return topk_select(t, keys, ks, k, vis, out, top_buf, topk_fn, rows, n, err);
  const size_t nt = cdiv(n, kIndexTile);
  if (!topk_select(t, tmax, nt, k, bufs.every, bufs.tpos, top_buf, topk_fn, rows, nt, err))
    return false;
  AotArg a[] = {AotArg::ptr("KEYS", "*i64", keys),
                AotArg::ptr("TPOS", "*i64", bufs.tpos),
                AotArg::ptr("OUT", "*i64", bufs.cand),
                AotArg::i32("n", static_cast<int32_t>(n)),
                AotArg::i32("ks", static_cast<int32_t>(ks))};
  AotConst c[] = {AotConst::ci("BN", kIndexTile), AotConst::ci("KK", k), t.pdl_const()};
  if (!t.run("_gather_tiles", u32(rows), u32(k), 1, a, 5, c, 3, err)) return false;
  return topk_select(t, bufs.cand, k * kIndexTile, k, vis, out, top_buf, topk_fn, rows,
                     k * kIndexTile, err);
}

inline bool score_keys(const Ctx& t, uint64_t score, uint64_t tmax, bool has_tmax, uint64_t out,
                       size_t rows, size_t n, std::string& err) {
  AotArg a[] = {AotArg::ptr("S", "*fp32", score),
                AotArg::ptr("OUT", "*i64", out),
                AotArg::i32("n", static_cast<int32_t>(n)),
                AotArg::ptr("TMAX", "*i64", has_tmax ? tmax : out),
                AotArg::i32("nt", static_cast<int32_t>(cdiv(n, kIndexTile)))};
  AotConst c[] = {AotConst::ci("BN", 1024), AotConst::ci("HAS_TMAX", has_tmax ? 1 : 0),
                  AotConst::ci("TB", kIndexTile), t.pdl_const()};
  return t.run("_score_keys", u32(rows), cdiv(n, 1024), 1, a, 5, c, 4, err);
}

// ---------------- Markov & Prefill Hadamard GEMM (tri_markov.zig) ----------------

struct MarkovScratch {
  uint64_t pv = 0;
  uint64_t pi = 0;
  uint64_t send = 0;
  uint64_t stage = 0;
};

struct Markov {
  uint64_t head = 0;
  uint64_t emb = 0;
  uint64_t none = 0;
  uint64_t slot = 0;
  uint64_t cache = 0;
  size_t world = 2;
  size_t rank_dim = 256;
  bool split = true;
  size_t n_cols = 0;
  size_t segs = 1;
  size_t seg0 = 0;
  size_t cols = 0;
  size_t b_tiles = 0;
  size_t s_tiles = 0;
  size_t n_part = 0;
  size_t bp = 0;

  void init(const Dsv41Config& c, const Dsv41Split& s, uint64_t head_, uint64_t emb_,
            uint64_t none_) {
    head = head_;
    emb = emb_;
    none = none_;
    slot = none_;
    world = s.world;
    rank_dim = c.markov_rank;
    split = (world > 1);
    n_cols = c.vocab / world;
    segs = split ? 1 : world;
    seg0 = split ? s.rank : 0;
    cols = segs * n_cols;
    b_tiles = cdiv(n_cols, kMarkovBn * kMarkovSub);
    s_tiles = cdiv(n_cols, kMarkovBc);
    n_part = s_tiles * segs;
    bp = std::max<size_t>(64, ceil_pow2(n_part));
  }

  bool bias(const Ctx& t, uint64_t tok, size_t t_stride, uint64_t slot_buf, uint64_t out,
            size_t o_row, size_t n, std::string& err) const {
    AotArg a[] = {AotArg::ptr("TOK", "*i64", tok),
                  AotArg::i32("t_stride", static_cast<int32_t>(t_stride)),
                  AotArg::ptr("SLOT", "*i32", slot_buf),
                  AotArg::ptr("EMB", "*bf16", emb),
                  AotArg::ptr("HEAD", "*fp16", head),
                  AotArg::ptr("OUT", "*fp16", out),
                  AotArg::i32("o_row", static_cast<int32_t>(o_row)),
                  AotArg::i32("n_rows", static_cast<int32_t>(n)),
                  AotArg::i32("n_cols", static_cast<int32_t>(n_cols)),
                  AotArg::i32("seg0", static_cast<int32_t>(seg0))};
    AotConst c[] = {AotConst::ci("BN", kMarkovBn), AotConst::ci("SUB", kMarkovSub),
                    AotConst::ci("RANK", rank_dim), AotConst::ci("NP", kMarkovNp), t.pdl_const()};
    return t.run("_bias", u32(b_tiles), u32(segs), 1, a, 10, c, 5, err);
  }

  bool fill(const Ctx& t, uint64_t tok, size_t k, uint64_t cache_buf, uint64_t slot_buf,
            std::string& err) {
    for (size_t r0 = 0; r0 < k; r0 += kMarkovNp) {
      if (!bias(t, tok + 8 * r0, 1, none, cache_buf + 2 * r0 * cols, cols,
                std::min(kMarkovNp, k - r0), err))
        return false;
    }
    cache = cache_buf;
    slot = slot_buf;
    return true;
  }

  bool local_best(const Ctx& t, uint64_t lg, uint64_t out, size_t ts, size_t n, size_t block,
                  size_t step_i, const MarkovScratch& sc, std::string& err) const {
    const size_t nc = n_cols;
    const size_t l_seg = n * block * nc;
    const uint64_t tok = out + 8 * step_i;
    if (!bias(t, tok, ts, slot, sc.stage, cols, n, err)) return false;
    AotArg as[] = {AotArg::ptr("LG", "*fp32", lg + 4 * step_i * nc),
                   AotArg::i32("l_seg", static_cast<int32_t>(l_seg)),
                   AotArg::i32("l_row", static_cast<int32_t>(block * nc)),
                   AotArg::ptr("TOK", "*i64", tok),
                   AotArg::i32("t_stride", static_cast<int32_t>(ts)),
                   AotArg::ptr("SLOT", "*i32", slot),
                   AotArg::ptr("CACHE", "*fp16", cache),
                   AotArg::i32("c_row", static_cast<int32_t>(cols)),
                   AotArg::ptr("STAGE", "*fp16", sc.stage),
                   AotArg::i32("s_row", static_cast<int32_t>(cols)),
                   AotArg::ptr("PV", "*fp32", sc.pv),
                   AotArg::ptr("PI", "*i32", sc.pi),
                   AotArg::i32("n_rows", static_cast<int32_t>(n)),
                   AotArg::i32("n_cols", static_cast<int32_t>(nc)),
                   AotArg::i32("seg0", static_cast<int32_t>(seg0)),
                   AotArg::i32("n_part", static_cast<int32_t>(n_part))};
    AotConst cs[] = {AotConst::ci("BC", kMarkovBc), t.pdl_const()};
    if (!t.run("_score", u32(s_tiles), u32(segs), 1, as, 16, cs, 2, err)) return false;

    AotArg af[] = {AotArg::ptr("PV", "*fp32", sc.pv),
                   AotArg::ptr("PI", "*i32", sc.pi),
                   AotArg::i32("n_part", static_cast<int32_t>(n_part)),
                   AotArg::ptr("OUT", "*i64", out + 8 * (step_i + 1)),
                   AotArg::i32("o_stride", static_cast<int32_t>(ts)),
                   AotArg::ptr("SEND", "*fp32", sc.send),
                   AotArg::i32("send", split ? 1 : 0)};
    AotConst cf[] = {AotConst::ci("BP", bp), t.pdl_const()};
    return t.run("_finish", u32(n), 1, 1, af, 7, cf, 2, err);
  }

  bool pick(const Ctx& t, uint64_t g, uint64_t out, size_t ts, size_t n, size_t step_i,
            std::string& err) const {
    if (world != 2) {
      if (launch_pick_world(g, n, world, out + 8 * (step_i + 1), ts, t.stream) != 0) {
        err = "launch_pick_world failed";
        return false;
      }
      return true;
    }
    AotArg a[] = {AotArg::ptr("G", "*fp32", g),
                  AotArg::i32("n_rows", static_cast<int32_t>(n)),
                  AotArg::ptr("OUT", "*i64", out + 8 * (step_i + 1)),
                  AotArg::i32("o_stride", static_cast<int32_t>(ts))};
    AotConst c[] = {AotConst::ci("WORLD", world), t.pdl_const()};
    return t.run("_pick", u32(n), 1, 1, a, 4, c, 2, err);
  }
};

inline bool prefill_gemm(const Ctx& t, uint64_t xh, uint64_t wq, uint64_t h, uint64_t svh,
                         uint64_t out, bool out_fp32, size_t os, size_t m, size_t k, size_t n,
                         std::string& err) {
  constexpr size_t bm = 128;
  constexpr size_t bk = 32;
  constexpr size_t group = 8;
  AotArg a[] = {AotArg::ptr("X", "*fp16", xh),
                AotArg::ptr("W", "*fp16", wq),
                AotArg::ptr("H", "*bf16", h),
                AotArg::ptr("SVH", "*fp16", svh),
                AotArg::ptr("BIAS", "*fp16", svh),
                AotArg::ptr("OUT", out_fp32 ? "*fp32" : "*bf16", out),
                AotArg::i32("M", static_cast<int32_t>(m)),
                AotArg::i32("o_stride", static_cast<int32_t>(os))};
  AotConst c[] = {AotConst::ci("K", k),      AotConst::ci("N", n),
                  AotConst::ci("BM", bm),    AotConst::ci("BK", bk),
                  AotConst::ci("GROUP", group), AotConst::ci("HAS_BIAS", 0),
                  AotConst::cf("SCALE", kHadScale)};
  return t.run("_gemm", cdiv(m, bm) * u32(n / kGemmBn), 1, 1, a, 8, c, 7, err);
}

}  // namespace bf::dsv41::tri
