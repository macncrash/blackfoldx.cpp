// blackfold-xpu-probe: discovers the Intel GPU through Level Zero, compiles qwen4_bmg.cl with ocloc and
// measures the memory-bound kernels of Qwen4-35B-A3B on the card, then projects decode tok/s from the
// measured GB/s.  Everything printed as "measured" comes from a timed run on the device; "projected"
// lines are arithmetic on those numbers (see the model printed with them).
//
//   blackfold-xpu-probe [--iters N] [--kernels PATH/qwen4_bmg.cl] [--launch-us X] [--skip-kernels]
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#include "blackfold/xpu_runtime.hpp"

using namespace bf::xpu;
namespace geom = bf::xpu::geom;

namespace {

using Clock = std::chrono::steady_clock;

inline int32_t I(long long v) { return static_cast<int32_t>(v); }
inline int64_t L(long long v) { return static_cast<int64_t>(v); }
inline uint32_t cdiv(long long a, long long b) { return static_cast<uint32_t>((a + b - 1) / b); }
inline Dim3 D1(uint32_t x) { return Dim3{x, 1, 1}; }
inline Dim3 D2(uint32_t x, uint32_t y) { return Dim3{x, y, 1}; }
inline void* off(void* p, size_t b) { return static_cast<char*>(p) + b; }

uint16_t f2bf(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

struct Probe {
  Device dev;
  Module mod;
  int iters = 50;
};

#define CHECK(call)                                                       \
  do {                                                                    \
    if (!(call)) {                                                        \
      std::fprintf(stderr, "probe error at %s:%d: %s\n", __FILE__, __LINE__, err.c_str()); \
      return false;                                                       \
    }                                                                     \
  } while (0)

// Average microseconds of `n` back-to-back submissions of fn(i) followed by one synchronize.
bool time_batched(Device& dev, int warm, int n, const std::function<bool(int)>& fn, double& us, std::string& err) {
  for (int i = 0; i < warm; ++i)
    if (!fn(i)) return false;
  if (!dev.synchronize(err)) return false;
  const auto t0 = Clock::now();
  for (int i = 0; i < n; ++i)
    if (!fn(i)) return false;
  if (!dev.synchronize(err)) return false;
  us = std::chrono::duration<double, std::micro>(Clock::now() - t0).count() / n;
  return true;
}

// Average microseconds of fn(i) + synchronize each iteration (end-to-end latency).
bool time_sync_each(Device& dev, int warm, int n, const std::function<bool(int)>& fn, double& us, std::string& err) {
  for (int i = 0; i < warm; ++i)
    if (!fn(i) || !dev.synchronize(err)) return false;
  const auto t0 = Clock::now();
  for (int i = 0; i < n; ++i)
    if (!fn(i) || !dev.synchronize(err)) return false;
  us = std::chrono::duration<double, std::micro>(Clock::now() - t0).count() / n;
  return true;
}

struct Results {
  double copy_gbs = 0, read_gbs = 0, launch_us = 0;
  double lm_head_us = 0, lm_head_gbs = 0;
  double mx_us = 0, mx_gbs = 0;
  double moe_us = 0, moe_gbs = 0, moe_bytes_layer = 0;
  double ple_host_us = 0, ple_dev_us = 0, ple_host_batched_us = 0;
  bool have_gemv = false, have_moe = false;
};

// --- raw VRAM bandwidth ------------------------------------------------------------------------
bool bench_copy(Probe& c, Results& r, std::string& err) {
  size_t bytes = 512u << 20;
  const uint64_t vram = c.dev.info().vram_bytes;
  if (vram && bytes > vram / 8) bytes = static_cast<size_t>(vram / 8) & ~size_t(4095);
  Buffer a = c.dev.alloc_device(bytes, err), b = c.dev.alloc_device(bytes, err);
  if (!a || !b) return err.empty() ? (err = "alloc failed", false) : false;
  CHECK(c.dev.fill(a.ptr(), 0x5a, bytes, err));
  double us = 0;
  CHECK(time_batched(c.dev, 2, c.iters, [&](int) { return c.dev.copy(b.ptr(), a.ptr(), bytes, err); }, us, err));
  r.copy_gbs = 2.0 * static_cast<double>(bytes) / (us * 1e3);  // read + write
  std::printf("  VRAM copy (D2D %zu MiB):      %8.1f GB/s read+write  (%.1f GB/s one-way)   [%.0f us/copy]\n", bytes >> 20,
              r.copy_gbs, r.copy_gbs / 2, us);

  if (c.mod.valid()) {
    Kernel rd;
    CHECK(c.mod.kernel("q4_bw_read", rd, err));
    const uint64_t n16 = bytes / 16;
    const uint32_t groups = 8192;
    Buffer sink = c.dev.alloc_device(static_cast<size_t>(groups) * geom::kBwWg * sizeof(uint32_t), err);
    if (!sink) return false;
    CHECK(time_batched(c.dev, 2, c.iters,
                       [&](int) { return rd.launch(D1(groups), D1(geom::kBwWg), err, a.ptr(), sink.ptr(), n16); }, us, err));
    r.read_gbs = static_cast<double>(bytes) / (us * 1e3);
    std::printf("  VRAM streaming read kernel:  %8.1f GB/s            [%.0f us for %zu MiB]\n", r.read_gbs, us, bytes >> 20);
  }
  return true;
}

bool bench_launch(Probe& c, Results& r, std::string& err) {
  Kernel k;
  CHECK(c.mod.kernel("q4_hc_act", k, err));
  Buffer x = c.dev.alloc_device(4096, err), y = c.dev.alloc_device(4096, err);
  CHECK(c.dev.fill(x.ptr(), 0, 4096, err));
  double us = 0;
  CHECK(time_batched(c.dev, 16, 2000, [&](int) { return k.launch(D1(1), D1(geom::kElemWg), err, x.ptr(), y.ptr(), L(16), I(4), I(0)); },
                     us, err));
  r.launch_us = us;
  std::printf("  kernel launch (tiny, back-to-back): %6.2f us/launch\n", us);
  return true;
}

// --- dense GEMV ----------------------------------------------------------------------------------
// Several weight copies are cycled so the working set exceeds the L2 and the figure is VRAM-bound.
bool bench_gemv(Probe& c, const char* name, const char* kernel, int n, int k, size_t w_bytes_per_row_x2, int mode,
                double& out_us, double& out_gbs, std::string& err) {
  Kernel kern;
  CHECK(c.mod.kernel(kernel, kern, err));
  const size_t wbytes = static_cast<size_t>(n) * w_bytes_per_row_x2 / 2;  // weight bytes
  size_t sbytes = 0;
  if (mode == 1 || mode == 11) sbytes = static_cast<size_t>(n) * (k / 32);  // MXFP8 UE8M0 scales
  if (mode == 0 || mode == 10) sbytes = static_cast<size_t>(n) * 4;         // W8A16 row scales
  const size_t per = wbytes + sbytes;
  int copies = static_cast<int>(std::clamp<size_t>((384u << 20) / per, 1, 64));
  std::vector<Buffer> w(copies), s(copies);
  std::vector<float> rs(static_cast<size_t>(n), 0.01f);
  std::vector<uint16_t> xh(static_cast<size_t>(k), f2bf(1.0f));
  Buffer x = c.dev.alloc_device(static_cast<size_t>(k) * 2, err), y = c.dev.alloc_device(static_cast<size_t>(n) * 2, err);
  if (!x || !y) return false;
  CHECK(c.dev.upload(x.ptr(), xh.data(), xh.size() * 2, err));
  for (int i = 0; i < copies; ++i) {
    w[i] = c.dev.alloc_device(wbytes, err);
    if (!w[i]) return false;
    CHECK(c.dev.fill(w[i].ptr(), (mode == 1 || mode == 11) ? 0x38 : 0x01, wbytes, err));  // E4M3 1.0 / int8 1
    s[i] = c.dev.alloc_device(std::max<size_t>(sbytes, 16), err);
    if (!s[i]) return false;
    if (mode == 0 || mode == 10) CHECK(c.dev.upload(s[i].ptr(), rs.data(), rs.size() * 4, err));
    else CHECK(c.dev.fill(s[i].ptr(), 127, std::max<size_t>(sbytes, 16), err));  // UE8M0 2^0
  }
  CHECK(c.dev.synchronize(err));
  const Dim3 g = D1(cdiv(n, geom::kGemvCols)), l = D1(geom::kGemvWg);
  double us = 0;
  CHECK(time_batched(c.dev, copies, std::max(c.iters, copies),
                     [&](int i) {
                       const int j = i % copies;
                       // w8a16: (x, w, row_scale, y, ...)   mxfp8: (x, w, ue8m0_scale, y, ...)
                       if (mode == 10) return kern.launch(D1(cdiv(n, 16)), l, err, x.ptr(), w[j].ptr(), s[j].ptr(), y.ptr(), I(n), I(k));
                       if (mode == 11) return kern.launch(g, l, err, x.ptr(), w[j].ptr(), s[j].ptr(), y.ptr(), I(n), I(k));
                       return kern.launch(g, l, err, x.ptr(), w[j].ptr(), s[j].ptr(), y.ptr(), I(1), I(n), I(k));
                     },
                     us, err));
  out_us = us;
  out_gbs = static_cast<double>(per + static_cast<size_t>(k) * 2 + static_cast<size_t>(n) * 2) / (us * 1e3);
  std::printf("  %-34s %8.1f us   %8.1f GB/s   (%.1f MB weights, %d rotating copies)\n", name, us, out_gbs,
              static_cast<double>(per) / 1e6, copies);
  return true;
}

// --- routed NVFP4 experts ----------------------------------------------------------------------
bool bench_moe(Probe& c, Results& r, std::string& err) {
  const int E = 256, top_k = 8, hidden = 2048, inter = 512;
  const size_t w_gu = static_cast<size_t>(inter) * (hidden / 2), s_gu = static_cast<size_t>(inter) * (hidden / 16);
  const size_t w_dn = static_cast<size_t>(hidden) * (inter / 2), s_dn = static_cast<size_t>(hidden) * (inter / 16);
  Kernel gu, dn;
  CHECK(c.mod.kernel("q4_moe_nvfp4_gate_up", gu, err));
  CHECK(c.mod.kernel("q4_moe_nvfp4_down", dn, err));
  struct Proj { Buffer w, s, tw, ts, tg; size_t wb, sb; };
  Proj pr[3] = {{{}, {}, {}, {}, {}, w_gu, s_gu}, {{}, {}, {}, {}, {}, w_gu, s_gu}, {{}, {}, {}, {}, {}, w_dn, s_dn}};
  const std::vector<float> gs(E, 1.0f);
  for (Proj& p : pr) {
    p.w = c.dev.alloc_device(p.wb * E, err);
    p.s = c.dev.alloc_device(p.sb * E, err);
    if (!p.w || !p.s) return false;
    CHECK(c.dev.fill(p.w.ptr(), 0x22, p.wb * E, err));  // FP4 code 2 = 1.0
    CHECK(c.dev.fill(p.s.ptr(), 0x38, p.sb * E, err));  // E4M3 1.0
    std::vector<uint64_t> tw(E), ts(E);
    for (int e = 0; e < E; ++e) {
      tw[e] = reinterpret_cast<uint64_t>(off(p.w.ptr(), p.wb * e));
      ts[e] = reinterpret_cast<uint64_t>(off(p.s.ptr(), p.sb * e));
    }
    p.tw = c.dev.alloc_device(E * 8, err);
    p.ts = c.dev.alloc_device(E * 8, err);
    p.tg = c.dev.alloc_device(E * 4, err);
    if (!p.tw || !p.ts || !p.tg) return false;
    CHECK(c.dev.upload(p.tw.ptr(), tw.data(), E * 8, err));
    CHECK(c.dev.upload(p.ts.ptr(), ts.data(), E * 8, err));
    CHECK(c.dev.upload(p.tg.ptr(), gs.data(), E * 4, err));
  }
  const int sets = std::max(c.iters, 32);
  std::vector<int32_t> picks(static_cast<size_t>(sets) * top_k);
  for (int i = 0; i < sets; ++i)
    for (int j = 0; j < top_k; ++j) picks[static_cast<size_t>(i) * top_k + j] = (i * top_k + j * 31 + i / 7) % E;
  Buffer dp = c.dev.alloc_device(picks.size() * 4, err);
  std::vector<uint16_t> xh(hidden, f2bf(1.0f));
  Buffer x = c.dev.alloc_device(hidden * 2, err), h = c.dev.alloc_device(top_k * inter * 2, err), eo = c.dev.alloc_device(top_k * hidden * 2, err);
  if (!dp || !x || !h || !eo) return false;
  CHECK(c.dev.upload(dp.ptr(), picks.data(), picks.size() * 4, err));
  CHECK(c.dev.upload(x.ptr(), xh.data(), xh.size() * 2, err));
  double us = 0;
  CHECK(time_batched(c.dev, 8, sets,
                     [&](int i) {
                       void* pk = off(dp.ptr(), static_cast<size_t>(i % sets) * top_k * 4);
                       return gu.launch(D2(cdiv(inter, geom::kGemvCols), top_k), D1(geom::kMoeWg), err, x.ptr(), pk, pr[0].tw.ptr(),
                                        pr[0].ts.ptr(), pr[0].tg.ptr(), pr[1].tw.ptr(), pr[1].ts.ptr(), pr[1].tg.ptr(), h.ptr(),
                                        I(top_k), I(hidden), I(inter), I(E)) &&
                              dn.launch(D2(cdiv(hidden, geom::kGemvCols), top_k), D1(geom::kMoeWg), err, h.ptr(), pk, pr[2].tw.ptr(),
                                        pr[2].ts.ptr(), pr[2].tg.ptr(), eo.ptr(), I(top_k), I(hidden), I(inter), I(E));
                     },
                     us, err));
  r.moe_us = us;
  r.moe_bytes_layer = static_cast<double>(top_k) * (2.0 * (w_gu + s_gu) + (w_dn + s_dn));
  r.moe_gbs = r.moe_bytes_layer / (us * 1e3);
  r.have_moe = true;
  std::printf("  q4_moe_nvfp4 top_k=8 of 256 experts: %8.1f us/layer   %8.1f GB/s   (%.2f MB touched per layer; gate+up+down kernels)\n",
              us, r.moe_gbs, r.moe_bytes_layer / 1e6);
  Kernel gu1, dn1;
  if (c.mod.kernel("q4_moe_nvfp4_gate_up_r1", gu1, err) && c.mod.kernel("q4_moe_nvfp4_down_r1", dn1, err)) {
    double us1 = 0;
    CHECK(time_batched(c.dev, 8, sets,
                       [&](int i) {
                         void* pk = off(dp.ptr(), static_cast<size_t>(i % sets) * top_k * 4);
                         return gu1.launch(D2(cdiv(inter, 16), top_k), D1(geom::kMoeWg), err, x.ptr(), pk, pr[0].tw.ptr(),
                                           pr[0].ts.ptr(), pr[0].tg.ptr(), pr[1].tw.ptr(), pr[1].ts.ptr(), pr[1].tg.ptr(), h.ptr(),
                                           I(top_k), I(hidden), I(inter), I(E)) &&
                                dn1.launch(D2(cdiv(hidden, 32), top_k), D1(geom::kMoeWg), err, h.ptr(), pk, pr[2].tw.ptr(),
                                           pr[2].ts.ptr(), pr[2].tg.ptr(), eo.ptr(), I(top_k), I(hidden), I(inter), I(E));
                       },
                       us1, err));
    const double gbs1 = r.moe_bytes_layer / (us1 * 1e3);
    r.moe_us = us1;
    r.moe_gbs = gbs1;
    std::printf("  q4_moe_nvfp4_r1 (SLM+shfl) top_k=8 : %8.1f us/layer   %8.1f GB/s\n", us1, gbs1);
  }
  return true;
}

bool bench_xmx(Probe& c, std::string& err) {
  Kernel kbf, kmx;
  if (!c.mod.kernel("q4_xmx_gemm_bf16", kbf, err) || !c.mod.kernel("q4_xmx_gemm_mxfp8", kmx, err)) return true;
  const int M = 256, N = 8192, K = 2048;
  Buffer x = c.dev.alloc_device(static_cast<size_t>(M) * K * 2, err);
  Buffer wbf = c.dev.alloc_device(static_cast<size_t>(N) * K * 2, err);
  Buffer wmx = c.dev.alloc_device(static_cast<size_t>(N) * K, err);
  Buffer smx = c.dev.alloc_device(static_cast<size_t>(N) * (K / 32), err);
  Buffer y = c.dev.alloc_device(static_cast<size_t>(M) * N * 2, err);
  if (!x || !wbf || !wmx || !smx || !y) return false;
  CHECK(c.dev.fill(x.ptr(), 0x3c, x.bytes(), err));
  CHECK(c.dev.fill(wbf.ptr(), 0x3c, wbf.bytes(), err));
  CHECK(c.dev.fill(wmx.ptr(), 0x38, wmx.bytes(), err));
  CHECK(c.dev.fill(smx.ptr(), 127, smx.bytes(), err));
  const Dim3 g = D2(cdiv(N, 64), cdiv(M, 32)), l = D1(128);
  double us_bf = 0, us_mx = 0;
  CHECK(time_batched(c.dev, 4, c.iters, [&](int) { return kbf.launch(g, l, err, x.ptr(), wbf.ptr(), y.ptr(), I(M), I(N), I(K)); }, us_bf, err));
  CHECK(time_batched(c.dev, 4, c.iters, [&](int) { return kmx.launch(g, l, err, x.ptr(), wmx.ptr(), smx.ptr(), y.ptr(), I(M), I(N), I(K)); }, us_mx, err));
  const double flops = 2.0 * M * N * K;
  std::printf("  q4_xmx_gemm_bf16  [256,8192,2048]  : %8.1f us   %7.2f TFLOPS  (Battlemage Xe2 DPAS)\n", us_bf, flops / (us_bf * 1e6));
  std::printf("  q4_xmx_gemm_mxfp8 [256,8192,2048]  : %8.1f us   %7.2f TFLOPS  (Battlemage Xe2 DPAS)\n", us_mx, flops / (us_mx * 1e6));
  return true;
}

// --- PLE gather: host USM over PCIe vs device VRAM ---------------------------------------------
bool bench_ple(Probe& c, Results& r, std::string& err) {
  Kernel kern;
  CHECK(c.mod.kernel("q4_ple_gather", kern, err));
  const int heads = 16, head_dim = 128, max_n = 3, n_shards = 8;
  const int64_t rows_per_shard = 1000000;  // 64 MB + 8 MB per shard (the real table is 128 shards, ~11.5 GB)
  const size_t wb = static_cast<size_t>(rows_per_shard) * (head_dim / 2), sb = static_cast<size_t>(rows_per_shard) * (head_dim / 16);
  const std::vector<int64_t> mult = {1000003, 998244353, 1000000007};
  std::vector<int64_t> offs(heads, 0), vsz(heads, static_cast<int64_t>(n_shards) * rows_per_shard);
  std::vector<int32_t> order(heads);
  for (int h = 0; h < heads; ++h) order[h] = 2 + h / 8;
  std::vector<float> gs(n_shards, 1.0f);
  const int sets = std::max(c.iters, 32);
  std::vector<int32_t> ng(static_cast<size_t>(sets) * max_n);
  for (size_t i = 0; i < ng.size(); ++i) ng[i] = static_cast<int32_t>((i * 2654435761u) % 248320u);

  auto up = [&](const void* src, size_t bytes, Buffer& out) -> bool {
    out = c.dev.alloc_device(bytes, err);
    return out && c.dev.upload(out.ptr(), src, bytes, err);
  };
  Buffer dmult, doffs, dvsz, dord, dgs, dng, demb;
  if (!up(mult.data(), 24, dmult) || !up(offs.data(), heads * 8, doffs) || !up(vsz.data(), heads * 8, dvsz) ||
      !up(order.data(), heads * 4, dord) || !up(gs.data(), n_shards * 4, dgs) || !up(ng.data(), ng.size() * 4, dng))
    return false;
  demb = c.dev.alloc_device(heads * head_dim * 2, err);
  if (!demb) return false;

  for (int pass = 0; pass < 2; ++pass) {
    const bool host = pass == 0;
    std::vector<Buffer> bw(n_shards), bs(n_shards);
    std::vector<uint64_t> pw(n_shards), ps(n_shards);
    for (int s = 0; s < n_shards; ++s) {
      bw[s] = host ? c.dev.alloc_host(wb, err) : c.dev.alloc_device(wb, err);
      bs[s] = host ? c.dev.alloc_host(sb, err) : c.dev.alloc_device(sb, err);
      if (!bw[s] || !bs[s]) {
        std::printf("  PLE %s: allocation failed (%s)\n", host ? "host USM" : "device", err.c_str());
        err.clear();
        return true;
      }
      if (host) {
        std::memset(bw[s].ptr(), 0x22, wb);
        std::memset(bs[s].ptr(), 0x38, sb);
      } else {
        CHECK(c.dev.fill(bw[s].ptr(), 0x22, wb, err));
        CHECK(c.dev.fill(bs[s].ptr(), 0x38, sb, err));
      }
      pw[s] = reinterpret_cast<uint64_t>(bw[s].ptr());
      ps[s] = reinterpret_cast<uint64_t>(bs[s].ptr());
    }
    Buffer tw, ts;
    if (!up(pw.data(), n_shards * 8, tw) || !up(ps.data(), n_shards * 8, ts)) return false;
    CHECK(c.dev.synchronize(err));
    auto launch = [&](int i) {
      return kern.launch(D2(heads, 1), D1(geom::kPleGatherWg), err, off(dng.ptr(), static_cast<size_t>(i % sets) * max_n * 4), tw.ptr(),
                         ts.ptr(), dgs.ptr(), dmult.ptr(), doffs.ptr(), dvsz.ptr(), dord.ptr(), demb.ptr(), I(heads), I(head_dim),
                         I(max_n), I(n_shards), rows_per_shard);
    };
    double lat = 0, thr = 0;
    CHECK(time_sync_each(c.dev, 8, sets * 4, launch, lat, err));
    CHECK(time_batched(c.dev, 8, sets * 4, launch, thr, err));
    if (host) {
      r.ple_host_us = lat;
      r.ple_host_batched_us = thr;
    } else {
      r.ple_dev_us = lat;
    }
    std::printf("  q4_ple_gather (%s): %7.1f us latency (launch+gather+sync), %6.1f us batched   [16 rows x 72 B = %d B/token]\n",
                host ? "pinned HOST USM over PCIe" : "device VRAM             ", lat, thr, heads * (head_dim / 2 + head_dim / 16));
  }
  return true;
}

// --- tok/s projection ----------------------------------------------------------------------------
// Bytes streamed per decoded token from Qwen4-35B-A3B's geometry (INT8 dense, NVFP4 experts).
void project(const Results& r, double launch_us) {
  const double hidden = 2048, S = 4, W = hidden * S, LR = 256, vocab = 248320;
  const double hc = 2.0 * (LR * W + W * LR) + 2.0 * (S * W * 2);       // 2 HC per layer (INT8 mixers, BF16 inject)
  const double gdn = 8192 * hidden + 4096 * hidden + hidden * 4096 + 2.0 * 32 * hidden * 2;  // qkv, z, out (INT8), a/b (BF16)
  const double qsa = 8192 * hidden + 512 * hidden * 2 + hidden * 4096 + 640 * hidden;          // q, k, v, o, indexer (INT8)
  const double ffn = 256 * hidden + 3.0 * 512 * hidden;                                          // router + shared expert
  const double dense = 30 * (gdn + hc + ffn) + 10 * (qsa + hc + ffn) + vocab * hidden + (LR * W + W * LR);
  const double expert = 3.0 * 512 * 2048 * 0.5 + 3.0 * 512 * 2048 / 16;  // NVFP4 weights + E4M3 scales, one expert
  const int launches_per_token = 40 * 34 + 12;
  const double dense_bw = r.have_gemv ? r.lm_head_gbs : (r.copy_gbs / 2);
  const double moe_bw = r.have_moe ? r.moe_gbs : dense_bw;
  std::printf("\nProjection (arithmetic on the measured numbers above, not a measurement):\n");
  std::printf("  model: dense %.2f GB/token streamed at %.0f GB/s (measured lm_head GEMV) + experts at %.0f GB/s (measured q4_moe_nvfp4)\n",
              dense / 1e9, dense_bw, moe_bw);
  std::printf("         + %d kernel launches x %.1f us; attention/KV, argmax readback and host sync are NOT included\n", launches_per_token,
              launch_us);
  for (int w : {1, 8}) {
    const double slots = 8.0 * w;  // this backend reads each (row, slot) expert separately: no unique-expert grouping
    const double unique = 256.0 * (1.0 - std::pow(1.0 - 1.0 / 256.0, slots));
    for (int mode = 0; mode < (w == 1 ? 1 : 2); ++mode) {
      const double e_reads = mode == 0 ? slots : unique;
      const double t_us = dense / (dense_bw * 1e3) + 40.0 * e_reads * expert / (moe_bw * 1e3) + launches_per_token * launch_us;
      const double tps = w / (t_us * 1e-6);
      if (w == 1)
        std::printf("  W=1  : %7.2f ms/token -> %6.1f tok/s\n", t_us / 1e3, tps);
      else
        std::printf("  W=8  : %7.2f ms/window -> %6.1f tok/s if all 8 tokens accepted  [%s expert reads: %.0f/layer]\n", t_us / 1e3, tps,
                    mode == 0 ? "as implemented (per-slot)" : "with unique-expert grouping (not implemented)", e_reads);
    }
  }
  std::printf("  (W=8 = one verify window of a DFlash2-style round; the XPU engine has no drafter, so only W=1 is end-to-end.)\n");
}

}  // namespace

int main(int argc, char** argv) {
  Probe c;
  std::string kernels, err;
  double launch_override = -1;
  bool skip_kernels = false;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--iters" && i + 1 < argc) c.iters = std::max(4, std::atoi(argv[++i]));
    else if (a == "--kernels" && i + 1 < argc) kernels = argv[++i];
    else if (a == "--launch-us" && i + 1 < argc) launch_override = std::atof(argv[++i]);
    else if (a == "--skip-kernels") skip_kernels = true;
    else {
      std::fprintf(stderr, "usage: blackfold-xpu-probe [--iters N] [--kernels FILE.cl] [--launch-us X] [--skip-kernels]\n");
      return a == "-h" || a == "--help" ? 0 : 1;
    }
  }

  if (!c.dev.open(err)) {
    std::fprintf(stderr, "blackfold-xpu-probe: %s\n", err.c_str());
    return 1;
  }
  const DeviceInfo& di = c.dev.info();
  std::printf("== Intel XPU (Level Zero) ==\n");
  std::printf("  device        : %s\n", di.name.c_str());
  std::printf("  PCI device ID : 0x%04x (vendor 0x%04x)   ocloc target: %s\n", di.device_id, di.vendor_id,
              ocloc_device_for_pci(di.device_id).empty() ? "(not Battlemage; will try bmg / bmg-g21 / xe2-hpg)" : ocloc_device_for_pci(di.device_id).c_str());
  std::printf("  VRAM          : %.2f GB (%.2f GiB), max single allocation %.2f GiB\n", static_cast<double>(di.vram_bytes) / 1e9,
              static_cast<double>(di.vram_bytes) / (1ull << 30), static_cast<double>(di.max_alloc_bytes) / (1ull << 30));
  std::printf("  Xe-cores      : %u (%u slices x %u subslices), %u EUs/subslice x %u threads, SIMD%u\n", di.xe_cores(), di.slices,
              di.subslices_per_slice, di.eus_per_subslice, di.threads_per_eu, di.simd_width);
  std::printf("  clock         : %u MHz core", di.core_clock_mhz);
  if (di.mem_clock_mhz) std::printf(", memory %u MHz x %u-bit", di.mem_clock_mhz, di.mem_bus_width);
  std::printf("\n  max work-group: %u items, %u B shared local memory\n", di.max_workgroup_size, di.max_shared_local_mem);
  std::printf("  PLE placement : %s\n", (di.vram_bytes == 0 || di.vram_bytes < (40ull << 30)) ? "128 NVFP4 shards (~11.5 GB) -> pinned host USM (VRAM < 40 GiB)"
                                                                                              : "shards fit in VRAM");

  if (skip_kernels) return 0;
  if (kernels.empty()) kernels = locate_kernel_source("qwen4_bmg.cl");
  if (kernels.empty()) {
    std::fprintf(stderr, "qwen4_bmg.cl not found; pass --kernels FILE or set BLACKFOLD_XPU_KERNELS\n");
    return 2;
  }
  std::printf("\n== Compiling %s (ocloc -device %s) ==\n", kernels.c_str(), ocloc_device_for_pci(di.device_id).empty() ? "bmg" : ocloc_device_for_pci(di.device_id).c_str());
  const auto t0 = Clock::now();
  if (!c.dev.load_module(kernels, kDefaultBuildOpts, c.mod, err)) {
    std::fprintf(stderr, "kernel build failed:\n%s\n", err.c_str());
    return 2;
  }
  std::printf("  module ready (%s) in %.2f s; cache: %s\n", c.mod.native() ? "native binary" : "driver JIT from SPIR-V",
              std::chrono::duration<double>(Clock::now() - t0).count(), kCacheDir);

  Results r;
  std::printf("\n== Measured (iters=%d) ==\n", c.iters);
  bool ok = bench_copy(c, r, err) && bench_launch(c, r, err);
  if (ok) {
    double us = 0, gbs = 0;
    ok = bench_gemv(c, "q4_gemv_w8a16 [248320,2048] lm_head", "q4_gemv_w8a16", 248320, 2048, 2u * 2048, 0, us, gbs, err);
    ok = ok && bench_gemv(c, "q4_gemv_w8a16_r1 [248320,2048] SLM ", "q4_gemv_w8a16_r1", 248320, 2048, 2u * 2048, 10, us, gbs, err);
    r.lm_head_us = us, r.lm_head_gbs = gbs, r.have_gemv = ok;
  }
  if (ok) {
    double us = 0, gbs = 0;
    ok = bench_gemv(c, "q4_gemv_mxfp8  [8192,2048] in_proj_qkv", "q4_gemv_mxfp8", 8192, 2048, 2u * 2048, 1, us, gbs, err);
    ok = ok && bench_gemv(c, "q4_gemv_mxfp8_r1 [8192,2048] SLM+LUT ", "q4_gemv_mxfp8_r1", 8192, 2048, 2u * 2048, 11, us, gbs, err);
    r.mx_us = us, r.mx_gbs = gbs;
  }
  ok = ok && bench_moe(c, r, err);
  ok = ok && bench_xmx(c, err);
  ok = ok && bench_ple(c, r, err);
  if (!ok) {
    std::fprintf(stderr, "benchmark failed: %s\n", err.c_str());
    return 3;
  }
  if (r.ple_host_us > 0 && r.ple_dev_us > 0)
    std::printf("  host-USM PLE penalty vs VRAM: +%.1f us/token per gather (%.0f us per token over the 1 PLE layer)\n",
                r.ple_host_us - r.ple_dev_us, r.ple_host_us - r.ple_dev_us);

  project(r, launch_override > 0 ? launch_override : r.launch_us);
  return 0;
}
