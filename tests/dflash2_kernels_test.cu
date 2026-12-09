// Standalone verification of the M3 speculative-decode kernels: unique-expert grouped MoE, the
// zero-snapshot GDN / QSA / PLE verify + commit path, tap capture, greedy acceptance, and the
// Qwen4-35B-A3B-DFlash2 drafter kernels.
//
//   nvcc -std=c++20 -O2 -arch=sm_121a -Iinclude -Ikernels/cuda \
//        tests/dflash2_kernels_test.cu kernels/cuda/qwen4_gemv.cu kernels/cuda/qwen4_layers.cu \
//        kernels/cuda/dflash2_kernels.cu -o dflash2_kernels_test && ./dflash2_kernels_test
//   (src/engine/parallel_upload.cu is #included below for the M4 NVFP4 uploader test.)
//
// Verify / commit launchers are compared bit for bit with the equivalent sequence of one-row
// decode launches (the engine's ground truth); DFlash2 kernels are compared with CPU references
// that round to BF16 at the same points as the kernel: exactly (bitwise) where the kernel uses
// only correctly rounded FP32 operations, within a tolerance where libm (exp / pow / sin / cos)
// or reduction order differs between host and device.  Exit status is non-zero on any failure.
#include "blackfold/dflash2.hpp"
#include "blackfold/parallel_upload.hpp"
#include "blackfold/qwen4_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <numeric>
#include <string>
#include <vector>

// The CMake test target links blackfold_core (kernels) only, not blackfold_engine, so the uploader
// under test is compiled into this translation unit.  Define BLACKFOLD_TEST_LINKS_ENGINE when
// linking against blackfold_engine instead.
#ifndef BLACKFOLD_TEST_LINKS_ENGINE
#include "../src/engine/parallel_upload.cu"
#endif

using namespace bf::qwen4;
namespace df = bf::dflash2;

static int g_checks = 0;
static int g_failures = 0;

#define BF_REQUIRE(cond, ...)                                                            \
  do {                                                                                   \
    ++g_checks;                                                                          \
    if (!(cond)) {                                                                       \
      ++g_failures;                                                                      \
      std::fprintf(stderr, "  FAIL %s:%d: (%s) ", __FILE__, __LINE__, #cond);            \
      std::fprintf(stderr, __VA_ARGS__);                                                 \
      std::fputc('\n', stderr);                                                          \
    }                                                                                    \
  } while (0)

#define CUDA_OK(expr)                                                                    \
  do {                                                                                   \
    const cudaError_t e_ = (expr);                                                       \
    if (e_ != cudaSuccess) {                                                             \
      std::fprintf(stderr, "FATAL %s:%d: %s -> %s\n", __FILE__, __LINE__, #expr,         \
                   cudaGetErrorString(e_));                                              \
      std::exit(2);                                                                      \
    }                                                                                    \
  } while (0)

// Launcher status check; aborts the current test function on failure.
#define LAUNCH_OK(expr)                                                                  \
  do {                                                                                   \
    const int e_ = (expr);                                                               \
    BF_REQUIRE(e_ == 0, "%s returned %d (%s)", #expr, e_,                                \
               cudaGetErrorString(static_cast<cudaError_t>(e_)));                        \
    if (e_ != 0) return;                                                                 \
  } while (0)

#define SYNC_OK() CUDA_OK(cudaDeviceSynchronize())

// ---------------------------------------------------------------------------------------------
// Host numerics
// ---------------------------------------------------------------------------------------------
static float h_bf2f(uint16_t b) {
  const uint32_t u = uint32_t(b) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}
static uint16_t h_f2bf(float x) {
  uint32_t u;
  std::memcpy(&u, &x, 4);
  if ((u & 0x7fffffffu) > 0x7f800000u) return uint16_t((u >> 16) | 0x40u);
  return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
static double rb(double x) { return h_bf2f(h_f2bf(static_cast<float>(x))); }
static double sigm(double x) { return 1.0 / (1.0 + std::exp(-x)); }

// Single correctly rounded FP32 operations (volatile: no FMA contraction, no excess precision),
// matching the kernels' __f*_rn intrinsics exactly.
static float f_add(float a, float b) {
  volatile float r = a + b;
  return r;
}
static float f_mul(float a, float b) {
  volatile float r = a * b;
  return r;
}
static float f_div(float a, float b) {
  volatile float r = a / b;
  return r;
}
static float f_rb(float x) { return h_bf2f(h_f2bf(x)); }

struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed) : s(seed) {}
  uint64_t next() {
    uint64_t z = (s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
  }
  double uni(double lo, double hi) { return lo + (hi - lo) * (double(next() >> 11) * 0x1p-53); }
  uint32_t below(uint32_t n) { return uint32_t(next() % n); }
};

static std::vector<uint16_t> rand_bf16(Rng& g, size_t n, double lo, double hi) {
  std::vector<uint16_t> v(n);
  for (auto& x : v) x = h_f2bf(float(g.uni(lo, hi)));
  return v;
}
static std::vector<float> rand_f32(Rng& g, size_t n, double lo, double hi) {
  std::vector<float> v(n);
  for (auto& x : v) x = float(g.uni(lo, hi));
  return v;
}
static std::vector<float> to_f(const std::vector<uint16_t>& v) {
  std::vector<float> o(v.size());
  for (size_t i = 0; i < v.size(); ++i) o[i] = h_bf2f(v[i]);
  return o;
}

// ---------------------------------------------------------------------------------------------
// Device buffers
// ---------------------------------------------------------------------------------------------
template <class T>
struct DevBuf {
  T* p = nullptr;
  size_t n = 0;
  DevBuf() = default;
  explicit DevBuf(size_t count) { alloc(count); }
  explicit DevBuf(const std::vector<T>& v) {
    alloc(v.size());
    upload(v);
  }
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;
  ~DevBuf() {
    if (p) cudaFree(p);
  }
  void alloc(size_t count) {
    n = count;
    CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&p), std::max<size_t>(count, 1) * sizeof(T)));
    CUDA_OK(cudaMemset(p, 0, std::max<size_t>(count, 1) * sizeof(T)));
  }
  void upload(const std::vector<T>& v) {
    CUDA_OK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
  }
  void set(T v) { upload(std::vector<T>(n, v)); }
  std::vector<T> get() const {
    std::vector<T> v(n);
    CUDA_OK(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
  }
  void copy_from(const DevBuf& o) { CUDA_OK(cudaMemcpy(p, o.p, n * sizeof(T), cudaMemcpyDeviceToDevice)); }
};

// ---------------------------------------------------------------------------------------------
// Comparisons
// ---------------------------------------------------------------------------------------------
// |got - ref| <= atol_frac * max|ref| + rtol * |ref| for every element.
static void check_close(const char* name, const std::vector<float>& got, const std::vector<double>& ref,
                        double atol_frac, double rtol) {
  BF_REQUIRE(got.size() == ref.size(), "%s: size %zu vs %zu", name, got.size(), ref.size());
  if (got.size() != ref.size()) return;
  double scale = 0.0;
  for (double r : ref) scale = std::max(scale, std::fabs(r));
  const double atol = atol_frac * scale + 1e-30;
  size_t bad = 0, first = 0;
  double worst = 0.0;
  for (size_t i = 0; i < got.size(); ++i) {
    const double err = std::fabs(double(got[i]) - ref[i]);
    const bool finite = std::isfinite(double(got[i]));
    if (!finite || err > atol + rtol * std::fabs(ref[i])) {
      if (bad == 0) first = i;
      ++bad;
    }
    if (finite) worst = std::max(worst, err);
  }
  std::printf("    %-52s n=%-8zu max|ref|=%-10.4g max_err=%-10.3g bad=%zu\n", name, got.size(), scale, worst, bad);
  BF_REQUIRE(bad == 0, "%s: %zu/%zu out of tolerance; first at %zu got %.8g ref %.8g", name, bad, got.size(), first,
             double(got[first]), ref[first]);
}

template <class T>
static void check_bits(const char* name, const std::vector<T>& a, const std::vector<T>& b) {
  size_t first = a.size(), diffs = 0;
  if (a.size() == b.size())
    for (size_t i = 0; i < a.size(); ++i)
      if (std::memcmp(&a[i], &b[i], sizeof(T)) != 0) {
        if (diffs == 0) first = i;
        ++diffs;
      }
  const bool same = a.size() == b.size() && diffs == 0;
  std::printf("    %-52s n=%-8zu bitwise %s (%zu diffs)\n", name, a.size(), same ? "identical" : "DIFFERENT", diffs);
  BF_REQUIRE(same, "%s: sizes %zu/%zu, %zu mismatches, first at %zu", name, a.size(), b.size(), diffs, first);
}

template <class T>
static std::vector<T> slice(const std::vector<T>& v, size_t at, size_t n) {
  return std::vector<T>(v.begin() + static_cast<ptrdiff_t>(at), v.begin() + static_cast<ptrdiff_t>(at + n));
}

static uint8_t rand_e4m3_scale(Rng& g) { return uint8_t(0x28u + g.below(0x19u)); }  // 0.25 .. 2.0

// =============================================================================================
// 1. Unique-expert grouped MoE: rows = W must equal W one-row launches bit for bit.
// =============================================================================================
struct MoeFixture {
  int E, H, I, SI, top_k;
  std::vector<DevBuf<uint8_t>*> owned;
  DevBuf<const uint8_t*> gw, gs, uw, us, dw, ds;
  DevBuf<float> ggs, ugs, dgs;
  DevBuf<uint16_t> sg, su, sd, seg;
  ExpertTable tb;
  Weight wsg, wsu, wsd, wseg;

  MoeFixture(Rng& g, int e, int h, int in, int si, int k) : E(e), H(h), I(in), SI(si), top_k(k) {
    std::vector<const uint8_t*> pgw, pgs, puw, pus, pdw, pds;
    std::vector<float> fg, fu, fd;
    auto make = [&](int n, int kk, std::vector<const uint8_t*>& pw, std::vector<const uint8_t*>& ps,
                    std::vector<float>& gsv, float gscale) {
      std::vector<uint8_t> w(size_t(n) * kk / 2), s(size_t(n) * kk / 16);
      for (auto& b : w) b = uint8_t(g.next() & 0xffu);
      for (auto& b : s) b = rand_e4m3_scale(g);
      owned.push_back(new DevBuf<uint8_t>(w));
      pw.push_back(owned.back()->p);
      owned.push_back(new DevBuf<uint8_t>(s));
      ps.push_back(owned.back()->p);
      gsv.push_back(float(g.uni(0.005, 0.02)) * gscale);
    };
    for (int x = 0; x < E; ++x) {
      make(I, H, pgw, pgs, fg, 6.0f);
      make(I, H, puw, pus, fu, 6.0f);
      make(H, I, pdw, pds, fd, 1.0f);
    }
    gw.alloc(E), gs.alloc(E), uw.alloc(E), us.alloc(E), dw.alloc(E), ds.alloc(E);
    gw.upload(pgw), gs.upload(pgs), uw.upload(puw), us.upload(pus), dw.upload(pdw), ds.upload(pds);
    ggs.alloc(E), ugs.alloc(E), dgs.alloc(E);
    ggs.upload(fg), ugs.upload(fu), dgs.upload(fd);
    tb.gate_w = gw.p;
    tb.gate_s = gs.p;
    tb.gate_gs = ggs.p;
    tb.up_w = uw.p;
    tb.up_s = us.p;
    tb.up_gs = ugs.p;
    tb.down_w = dw.p;
    tb.down_s = ds.p;
    tb.down_gs = dgs.p;
    tb.num_experts = E;
    sg.alloc(size_t(SI) * H), su.alloc(size_t(SI) * H), sd.alloc(size_t(H) * SI), seg.alloc(size_t(H));
    sg.upload(rand_bf16(g, size_t(SI) * H, -0.1, 0.1));
    su.upload(rand_bf16(g, size_t(SI) * H, -0.1, 0.1));
    sd.upload(rand_bf16(g, size_t(H) * SI, -0.1, 0.1));
    seg.upload(rand_bf16(g, size_t(H), -0.1, 0.1));
    for (Weight* w : {&wsg, &wsu, &wsd, &wseg}) w->format = WeightFormat::BF16;
    wsg.weight = sg.p;
    wsu.weight = su.p;
    wsd.weight = sd.p;
    wseg.weight = seg.p;
  }
  ~MoeFixture() {
    for (auto* b : owned) delete b;
  }
  int forward(const uint16_t* x, const int32_t* picks, const uint16_t* wts, uint16_t* out, void* ws, int rows,
              cudaStream_t st) const {
    return launch_moe_nvfp4_forward(x, picks, wts, tb, wsg, wsu, wsd, wseg, out, ws, rows, H, I, SI, top_k, st);
  }
  // `rows` one-row launches (the decode path).
  int forward_rowwise(const uint16_t* x, const int32_t* picks, const uint16_t* wts, uint16_t* out, void* ws,
                      int rows) const {
    for (int r = 0; r < rows; ++r) {
      const int e = forward(x + size_t(r) * H, picks + size_t(r) * top_k, wts + size_t(r) * top_k,
                            out + size_t(r) * H, ws, 1, nullptr);
      if (e) return e;
    }
    return 0;
  }
};

// Distinct experts per row; `hot` (when >= 0) appears in every row, so its group spans all rows.
static std::vector<int32_t> make_picks(Rng& g, int rows, int E, int top_k, int hot) {
  std::vector<int32_t> p(size_t(rows) * top_k);
  for (int r = 0; r < rows; ++r) {
    std::vector<int> pool(E);
    std::iota(pool.begin(), pool.end(), 0);
    for (int i = E - 1; i > 0; --i) std::swap(pool[i], pool[g.below(uint32_t(i + 1))]);
    if (hot >= 0) {
      auto it = std::find(pool.begin(), pool.end(), hot);
      std::swap(*it, pool[g.below(uint32_t(top_k))]);
    }
    for (int j = 0; j < top_k; ++j) p[size_t(r) * top_k + j] = pool[j];
  }
  return p;
}

static void moe_grouped_case(const char* label, int rows, int E, int H, int I, int SI, int top_k, int hot,
                             bool invalid, uint64_t seed) {
  std::printf("  %s: rows=%d E=%d hidden=%d inter=%d top_k=%d\n", label, rows, E, H, I, top_k);
  Rng g(seed);
  MoeFixture fx(g, E, H, I, SI, top_k);
  std::vector<int32_t> picks = make_picks(g, rows, E, top_k, hot);
  if (invalid && rows >= 3) {
    picks[size_t(1) * top_k + top_k - 1] = -1;     // out-of-range ids contribute zero
    picks[size_t(rows - 1) * top_k] = E + 5;
  }
  {
    std::vector<int> uses(E, 0);
    int dup = 0;
    for (int32_t e : picks)
      if (e >= 0 && e < E && uses[e]++ > 0) ++dup;
    std::printf("    duplicate (row, slot) pairs sharing an expert: %d of %zu\n", dup, picks.size());
  }
  const std::vector<uint16_t> x = rand_bf16(g, size_t(rows) * H, -1, 1);
  const std::vector<uint16_t> w = rand_bf16(g, size_t(rows) * top_k, 0.01, 0.3);
  DevBuf<uint16_t> dx(x), dw(w), outW(size_t(rows) * H), out1(size_t(rows) * H);
  DevBuf<int32_t> dp(picks);
  const size_t ws_bytes = moe_workspace_bytes(rows, H, I, SI, top_k);
  DevBuf<uint8_t> ws(ws_bytes), ws1(ws_bytes);
  LAUNCH_OK(fx.forward(dx.p, dp.p, dw.p, outW.p, ws.p, rows, nullptr));
  LAUNCH_OK(fx.forward_rowwise(dx.p, dp.p, dw.p, out1.p, ws1.p, rows));
  SYNC_OK();
  const std::vector<uint16_t> got = outW.get();
  char nm[128];
  std::snprintf(nm, sizeof nm, "moe grouped rows=%d == %d x rows=1", rows, rows);
  check_bits(nm, got, out1.get());
  bool nonzero = false;
  for (uint16_t v : got) nonzero = nonzero || (v & 0x7fffu) != 0;
  BF_REQUIRE(nonzero, "%s: output is all zero", label);
  std::printf("    workspace %zu bytes (rows=%d)\n", ws_bytes, rows);

  // CUDA Graph: capture once, then replay with new picks; nothing may depend on host-side counts.
  cudaStream_t st;
  CUDA_OK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  cudaGraph_t graph;
  cudaGraphExec_t exec;
  CUDA_OK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
  const int ec = fx.forward(dx.p, dp.p, dw.p, outW.p, ws.p, rows, st);
  CUDA_OK(cudaStreamEndCapture(st, &graph));
  BF_REQUIRE(ec == 0, "captured grouped launch returned %d", ec);
  if (ec == 0) {
    CUDA_OK(cudaGraphInstantiate(&exec, graph, 0));
    for (int round = 0; round < 3; ++round) {
      // Round 0: every row on the same top_k experts (num_unique = top_k); later: random.
      std::vector<int32_t> np = make_picks(g, rows, E, top_k, round == 2 ? -1 : 0);
      if (round == 0)
        for (int r = 0; r < rows; ++r)
          for (int j = 0; j < top_k; ++j) np[size_t(r) * top_k + j] = (j * 3 + 1) % E;
      dp.upload(np);
      CUDA_OK(cudaGraphLaunch(exec, st));
      CUDA_OK(cudaStreamSynchronize(st));
      LAUNCH_OK(fx.forward_rowwise(dx.p, dp.p, dw.p, out1.p, ws1.p, rows));
      SYNC_OK();
      std::snprintf(nm, sizeof nm, "moe graph replay %d (new picks) == rows=1", round);
      check_bits(nm, outW.get(), out1.get());
    }
    CUDA_OK(cudaGraphExecDestroy(exec));
  }
  CUDA_OK(cudaGraphDestroy(graph));
  CUDA_OK(cudaStreamDestroy(st));
}

static void test_moe_grouped() {
  std::printf("[moe grouped verify]\n");
  // Qwen4 geometry (hidden 2048, expert inter 512), W = 8, top-8 of 16 experts: heavy sharing.
  moe_grouped_case("verify W=8", 8, 16, 2048, 512, 512, 8, 3, false, 201);
  // W = 12 with one expert in every row (group of 12 > 8 -> two passes) and out-of-range picks.
  moe_grouped_case("verify W=12 hot expert", 12, 8, 256, 128, 128, 4, 3, true, 202);
  // Production expert count, W = 16.
  moe_grouped_case("verify W=16 E=256", 16, 256, 256, 128, 128, 8, 7, true, 203);
}

// =============================================================================================
// 2. GDN verify (read-only) + commit
// =============================================================================================
static void test_gdn_verify_commit() {
  std::printf("[gdn verify + commit]\n");
  Rng g(301);
  const int NK = 16, NV = 32, C = 2 * NK * 128 + NV * 128, W = 8, NVD = NV * 128;
  const float eps = 1e-6f;
  const std::vector<uint16_t> qkv = rand_bf16(g, size_t(W) * C, -1, 1), z = rand_bf16(g, size_t(W) * NVD, -2, 2),
                              b = rand_bf16(g, size_t(W) * NV, -2, 2), a = rand_bf16(g, size_t(W) * NV, -2, 2),
                              tail0 = rand_bf16(g, size_t(3) * C, -1, 1), cw = rand_bf16(g, size_t(C) * 4, -0.5, 0.5),
                              nw = rand_bf16(g, 128, 0.5, 1.5);
  const std::vector<float> alog = rand_f32(g, NV, -1.0, 0.5), dtb = rand_f32(g, NV, -1.0, 1.0),
                           st0 = rand_f32(g, size_t(NV) * 128 * 128, -0.1, 0.1);
  DevBuf<uint16_t> dqkv(qkv), dz(z), db(b), da(a), dcw(cw), dnw(nw);
  DevBuf<float> dalog(alog), ddtb(dtb);

  // Ground truth: W sequential one-row decode steps, snapshotting state / tail after each.
  DevBuf<uint16_t> tailS(tail0), outS(size_t(W) * NVD);
  DevBuf<float> stS(st0);
  std::vector<std::vector<float>> st_after(W);
  std::vector<std::vector<uint16_t>> tail_after(W);
  for (int r = 0; r < W; ++r) {
    LAUNCH_OK(launch_gdn_step(dqkv.p + size_t(r) * C, dz.p + size_t(r) * NVD, db.p + size_t(r) * NV,
                              da.p + size_t(r) * NV, tailS.p, dcw.p, dalog.p, ddtb.p, dnw.p, eps, stS.p, nullptr,
                              outS.p + size_t(r) * NVD, 1, NK, NV, 1, 0, nullptr));
    SYNC_OK();
    st_after[r] = stS.get();
    tail_after[r] = tailS.get();
  }

  // Verify: W rows, state / tail untouched.
  DevBuf<uint16_t> tailV(tail0), outV(size_t(W) * NVD);
  DevBuf<float> stV(st0);
  LAUNCH_OK(launch_gdn_verify(dqkv.p, dz.p, db.p, da.p, tailV.p, dcw.p, dalog.p, ddtb.p, dnw.p, eps, stV.p, outV.p, W,
                              NK, NV, 1, 0, nullptr));
  SYNC_OK();
  check_bits("gdn_verify out W=8 == 8 x gdn_step(rows=1)", outV.get(), outS.get());
  check_bits("gdn_verify leaves state untouched", stV.get(), st0);
  check_bits("gdn_verify leaves conv tail untouched", tailV.get(), tail0);

  // Commit by device-side accepted count, direct launches.
  DevBuf<int32_t> dacc(1);
  DevBuf<uint16_t> tailC(tail0);
  DevBuf<float> stC(st0);
  for (int acc : {1, 3, 5, 8}) {
    tailC.upload(tail0);
    stC.upload(st0);
    dacc.upload(std::vector<int32_t>{acc});
    LAUNCH_OK(launch_gdn_commit(dqkv.p, db.p, da.p, tailC.p, dcw.p, dalog.p, ddtb.p, stC.p, dacc.p, W, NK, NV, 0,
                                nullptr));
    SYNC_OK();
    char nm[96];
    std::snprintf(nm, sizeof nm, "gdn_commit accepted=%d state == %d x step", acc, acc);
    check_bits(nm, stC.get(), st_after[acc - 1]);
    std::snprintf(nm, sizeof nm, "gdn_commit accepted=%d conv tail == %d x step", acc, acc);
    check_bits(nm, tailC.get(), tail_after[acc - 1]);
  }

  // The whole verify + commit round captured once and replayed for different acceptance counts.
  cudaStream_t st;
  CUDA_OK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  cudaGraph_t graph;
  cudaGraphExec_t exec;
  CUDA_OK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
  const int e1 = launch_gdn_verify(dqkv.p, dz.p, db.p, da.p, tailC.p, dcw.p, dalog.p, ddtb.p, dnw.p, eps, stC.p,
                                   outV.p, W, NK, NV, 1, 0, st);
  const int e2 =
      launch_gdn_commit(dqkv.p, db.p, da.p, tailC.p, dcw.p, dalog.p, ddtb.p, stC.p, dacc.p, W, NK, NV, 0, st);
  CUDA_OK(cudaStreamEndCapture(st, &graph));
  BF_REQUIRE(e1 == 0 && e2 == 0, "capture launches returned %d / %d", e1, e2);
  if (e1 == 0 && e2 == 0) {
    CUDA_OK(cudaGraphInstantiate(&exec, graph, 0));
    for (int acc : {2, 8}) {
      tailC.upload(tail0);
      stC.upload(st0);
      dacc.upload(std::vector<int32_t>{acc});
      CUDA_OK(cudaGraphLaunch(exec, st));
      CUDA_OK(cudaStreamSynchronize(st));
      char nm[96];
      std::snprintf(nm, sizeof nm, "gdn graph verify+commit(acc=%d) out", acc);
      check_bits(nm, outV.get(), outS.get());
      std::snprintf(nm, sizeof nm, "gdn graph verify+commit(acc=%d) state", acc);
      check_bits(nm, stC.get(), st_after[acc - 1]);
      std::snprintf(nm, sizeof nm, "gdn graph verify+commit(acc=%d) tail", acc);
      check_bits(nm, tailC.get(), tail_after[acc - 1]);
    }
    CUDA_OK(cudaGraphExecDestroy(exec));
  }
  CUDA_OK(cudaGraphDestroy(graph));
  CUDA_OK(cudaStreamDestroy(st));
}

// =============================================================================================
// 3. QSA multi-row verify at a device position
// =============================================================================================
static void test_qsa_verify_devpos() {
  std::printf("[qsa verify devpos]\n");
  QsaConfig c;  // production: 16 / 2 heads, D 256, budget 2048, compress 4
  const int W = 8, max_ctx = 2080;
  const int H = c.heads, KV = c.kv_heads, D = c.head_dim, IH = c.index_heads, ID = c.index_head_dim;
  const size_t QG = size_t(H) * 2 * D, KN = size_t(KV) * D, IQK = size_t(IH + 1) * ID, OUT = size_t(H) * D;
  Rng g(401);
  const std::vector<uint16_t> qg = rand_bf16(g, W * QG, -3, 3), kn = rand_bf16(g, W * KN, -2, 2),
                              vn = rand_bf16(g, W * KN, -2, 2), iqk = rand_bf16(g, W * IQK, -2, 2);
  const std::vector<uint16_t> qw = rand_bf16(g, D, -0.3, 0.3), kw = rand_bf16(g, D, -0.3, 0.3),
                              iqw = rand_bf16(g, ID, -0.3, 0.3), ikw = rand_bf16(g, ID, -0.3, 0.3);
  // A random committed prefix (as if prefilled) in every cache.
  const std::vector<uint16_t> kc0 = rand_bf16(g, size_t(KV) * max_ctx * D, -1.5, 1.5),
                              vc0 = rand_bf16(g, size_t(KV) * max_ctx * D, -1.5, 1.5),
                              ic0 = rand_bf16(g, size_t(max_ctx) * ID, -1.5, 1.5);
  DevBuf<uint16_t> dqg(qg), dkn(kn), dvn(vn), diqk(iqk), dqw(qw), dkw(kw), diqw(iqw), dikw(ikw);
  DevBuf<uint16_t> kA(kc0), vA(vc0), iA(ic0), kB(kc0), vB(vc0), iB(ic0), oA(W * OUT), oB(W * OUT);
  DevBuf<uint8_t> wsA(qsa_workspace_bytes(W, max_ctx, c)), wsB(qsa_workspace_bytes(W, max_ctx, c));
  DevBuf<int32_t> dpos(1);

  cudaStream_t st;
  CUDA_OK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  cudaGraph_t graph;
  cudaGraphExec_t exec;
  CUDA_OK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
  const int ec = launch_qsa_verify_devpos(dqg.p, dkn.p, dvn.p, diqk.p, dqw.p, dkw.p, diqw.p, dikw.p, kB.p, vB.p, iB.p,
                                          oB.p, wsB.p, dpos.p, W, max_ctx, c, st);
  CUDA_OK(cudaStreamEndCapture(st, &graph));
  BF_REQUIRE(ec == 0, "captured qsa_verify_devpos returned %d", ec);
  if (ec != 0) return;
  CUDA_OK(cudaGraphInstantiate(&exec, graph, 0));

  for (int pos0 : {12, 2060}) {
    for (int via_graph = 0; via_graph < 2; ++via_graph) {
      kA.upload(kc0), vA.upload(vc0), iA.upload(ic0), kB.upload(kc0), vB.upload(vc0), iB.upload(ic0);
      dpos.upload(std::vector<int32_t>{pos0});
      LAUNCH_OK(launch_qsa_step(dqg.p, dkn.p, dvn.p, diqk.p, dqw.p, dkw.p, diqw.p, dikw.p, kA.p, vA.p, iA.p, oA.p,
                                nullptr, nullptr, wsA.p, W, pos0, max_ctx, c, nullptr));
      SYNC_OK();
      if (via_graph) {
        CUDA_OK(cudaGraphLaunch(exec, st));
        CUDA_OK(cudaStreamSynchronize(st));
      } else {
        LAUNCH_OK(launch_qsa_verify_devpos(dqg.p, dkn.p, dvn.p, diqk.p, dqw.p, dkw.p, diqw.p, dikw.p, kB.p, vB.p, iB.p,
                                           oB.p, wsB.p, dpos.p, W, max_ctx, c, nullptr));
        SYNC_OK();
      }
      const char* kind = pos0 + 1 > c.budget ? "sparse" : "dense";
      const char* how = via_graph ? "graph" : "direct";
      char nm[112];
      std::snprintf(nm, sizeof nm, "qsa verify W=8 pos=%d (%s, %s) out == qsa_step", pos0, kind, how);
      check_bits(nm, oB.get(), oA.get());
      std::snprintf(nm, sizeof nm, "qsa verify pos=%d (%s) k/v/idx caches == qsa_step", pos0, how);
      std::vector<uint16_t> ca = kA.get(), cb = kB.get();
      for (const auto* pr : {&vA, &iA}) {
        const std::vector<uint16_t> t = pr->get();
        ca.insert(ca.end(), t.begin(), t.end());
      }
      for (const auto* pr : {&vB, &iB}) {
        const std::vector<uint16_t> t = pr->get();
        cb.insert(cb.end(), t.begin(), t.end());
      }
      check_bits(nm, cb, ca);
    }
  }
  CUDA_OK(cudaGraphExecDestroy(exec));
  CUDA_OK(cudaGraphDestroy(graph));
  CUDA_OK(cudaStreamDestroy(st));
}

// =============================================================================================
// 4. PLE verify prep + read-only mix + commit
// =============================================================================================
static void test_ple_verify_commit() {
  std::printf("[ple verify + commit]\n");
  const int32_t eos = 248044;
  const int W = 8;
  // n-gram prep: several histories / EOS placements.
  const std::vector<std::vector<int32_t>> windows = {{5, 17, eos, 7, 8, eos, eos, 9},
                                                     {eos, 3, 4, 5, 6, 7, 8, 9},
                                                     {1, 2, 3, 4, 5, 6, 7, eos}};
  const std::vector<std::vector<int32_t>> hists = {{eos, eos}, {11, 12}, {eos, 12}, {12, eos}};
  DevBuf<int32_t> dtok(W), dhist(2), dng(size_t(W) * 3), dhs(2), dngs(3);
  for (const auto& win : windows)
    for (const auto& h0 : hists) {
      dtok.upload(win);
      dhist.upload(h0);
      dhs.upload(h0);
      LAUNCH_OK(launch_ple_verify_prep(dtok.p, dhist.p, dng.p, W, eos, nullptr));
      std::vector<int32_t> seq;
      for (int r = 0; r < W; ++r) {
        LAUNCH_OK(launch_ple_decode_prep(dtok.p + r, dhs.p, dngs.p, eos, nullptr));
        SYNC_OK();
        const std::vector<int32_t> t = dngs.get();
        seq.insert(seq.end(), t.begin(), t.end());
      }
      SYNC_OK();
      BF_REQUIRE(dng.get() == seq, "ple_verify_prep n-grams differ (hist %d,%d)", h0[0], h0[1]);
      BF_REQUIRE(dhist.get() == h0, "ple_verify_prep modified the history");
    }
  std::printf("    ple_verify_prep == 8 x ple_decode_prep for %zu windows x %zu histories\n", windows.size(),
              hists.size());

  Rng g(501);
  const int S = 4, D = 64, taps = 4, dil = 2, w = S * D, nt = (taps - 1) * dil;
  const float eps = 1e-6f;
  const std::vector<uint16_t> keys = rand_bf16(g, size_t(W) * w, -2, 2), vals = rand_bf16(g, size_t(W) * D, -2, 2),
                              h = rand_bf16(g, size_t(W) * w, -2, 2), tail0 = rand_bf16(g, size_t(nt) * w, -1, 1);
  const std::vector<float> nk = rand_f32(g, w, 0.5, 1.5), nq = rand_f32(g, w, 0.5, 1.5), nc = rand_f32(g, w, 0.5, 1.5),
                           cw = rand_f32(g, size_t(w) * taps, -0.5, 0.5);
  const std::vector<int32_t> toks = {5, 17, eos, 7, 8, eos, 9, 10}, hist0 = {eos, 3};
  DevBuf<uint16_t> dkeys(keys), dvals(vals), dh(h), dtail(tail0), dng_out(size_t(W) * w), dhout(size_t(W) * w);
  DevBuf<float> dnk(nk), dnq(nq), dnc(nc), dcw(cw);
  DevBuf<uint8_t> ws(ple_mix_workspace_bytes(W, S, D)), ws1(ple_mix_workspace_bytes(1, S, D));
  dtok.upload(toks);

  // Ground truth: W decode steps (prep + mix rows=1), snapshotting tail / history after each.
  DevBuf<uint16_t> tailS(tail0), houtS(size_t(W) * w);
  DevBuf<int32_t> histS(hist0), ngS(3);
  std::vector<std::vector<uint16_t>> tail_after(W);
  std::vector<std::vector<int32_t>> hist_after(W);
  for (int r = 0; r < W; ++r) {
    LAUNCH_OK(launch_ple_decode_prep(dtok.p + r, histS.p, ngS.p, eos, nullptr));
    LAUNCH_OK(launch_ple_mix(dkeys.p + size_t(r) * w, dvals.p + size_t(r) * D, dh.p + size_t(r) * w, dnk.p, dnq.p,
                             dnc.p, dcw.p, tailS.p, houtS.p + size_t(r) * w, ws1.p, eps, 1, S, D, taps, dil, nullptr));
    SYNC_OK();
    tail_after[r] = tailS.get();
    hist_after[r] = histS.get();
  }

  LAUNCH_OK(launch_ple_mix_readonly(dkeys.p, dvals.p, dh.p, dnk.p, dnq.p, dnc.p, dcw.p, dtail.p, dng_out.p, dhout.p,
                                    ws.p, eps, W, S, D, taps, dil, nullptr));
  SYNC_OK();
  check_bits("ple_mix_readonly h_out W=8 == 8 x ple_mix(rows=1)", dhout.get(), houtS.get());
  check_bits("ple_mix_readonly leaves the tail untouched", dtail.get(), tail0);
  {
    DevBuf<uint16_t> tailM(tail0), houtM(size_t(W) * w);
    LAUNCH_OK(launch_ple_mix(dkeys.p, dvals.p, dh.p, dnk.p, dnq.p, dnc.p, dcw.p, tailM.p, houtM.p, ws.p, eps, W, S, D,
                             taps, dil, nullptr));
    SYNC_OK();
    check_bits("ple_mix_readonly h_out == ple_mix(rows=8)", dhout.get(), houtM.get());
  }

  DevBuf<int32_t> dacc(1), histC(hist0);
  DevBuf<uint16_t> tailC(tail0);
  for (int acc : {1, 4, 6, 8}) {
    tailC.upload(tail0);
    histC.upload(hist0);
    dacc.upload(std::vector<int32_t>{acc});
    LAUNCH_OK(launch_ple_commit(dtok.p, dng_out.p, dacc.p, histC.p, tailC.p, W, S, D, taps, dil, nullptr));
    SYNC_OK();
    char nm[96];
    std::snprintf(nm, sizeof nm, "ple_commit accepted=%d tail == %d x ple_mix", acc, acc);
    check_bits(nm, tailC.get(), tail_after[acc - 1]);
    std::snprintf(nm, sizeof nm, "ple_commit accepted=%d history == %d x prep", acc, acc);
    check_bits(nm, histC.get(), hist_after[acc - 1]);
  }
}

// =============================================================================================
// 5. Greedy acceptance, device position advance, tap capture
// =============================================================================================
static void test_accept_and_taps() {
  std::printf("[spec accept greedy + taps]\n");
  const int B = 8;
  const std::vector<int32_t> draft = {100, 11, 12, 13, 14, 15, 16, 17};
  struct Case {
    const char* name;
    std::vector<int32_t> target;
    int want;
  };
  const std::vector<Case> cases = {
      {"full reject", {99, 12, 13, 14, 15, 16, 17, 18}, 1},
      {"partial accept", {11, 12, 13, 77, 15, 16, 17, 18}, 4},
      {"full accept", {11, 12, 13, 14, 15, 16, 17, 18}, 8},
  };
  DevBuf<int32_t> dd(draft), dt(B), dcount(1), dtoks(B), dnext(1), dpos(1);
  for (const Case& cs : cases) {
    dt.upload(cs.target);
    dtoks.set(-7);
    dpos.upload(std::vector<int32_t>{1000});
    LAUNCH_OK(launch_spec_accept_greedy(dd.p, dt.p, dcount.p, dtoks.p, dnext.p, B, nullptr));
    LAUNCH_OK(launch_advance_pos_dev(dpos.p, dcount.p, nullptr));
    SYNC_OK();
    const int cnt = dcount.get()[0];
    const std::vector<int32_t> tk = dtoks.get();
    BF_REQUIRE(cnt == cs.want, "%s: accepted %d, want %d", cs.name, cnt, cs.want);
    bool ok = true;
    for (int i = 0; i < B; ++i) ok = ok && tk[i] == (i < cs.want ? cs.target[i] : -7);
    BF_REQUIRE(ok, "%s: accepted tokens wrong", cs.name);
    BF_REQUIRE(dnext.get()[0] == cs.target[cs.want - 1], "%s: next anchor %d, want %d", cs.name, dnext.get()[0],
               cs.target[cs.want - 1]);
    BF_REQUIRE(dpos.get()[0] == 1000 + cs.want, "%s: pos %d", cs.name, dpos.get()[0]);
    std::printf("    accept %-16s count=%d next=%d pos=%d\n", cs.name, cnt, dnext.get()[0], dpos.get()[0]);
  }

  Rng g(601);
  const int rows = 3, hidden = 2048, streams = 4, taps = 3;
  const std::vector<uint16_t> src = rand_bf16(g, size_t(rows) * hidden, -4, 4),
                              hs = rand_bf16(g, size_t(rows) * streams * hidden, -4, 4);
  DevBuf<uint16_t> dsrc(src), dhs(hs), dtaps(size_t(rows) * taps * hidden);
  dtaps.set(0x1234);
  LAUNCH_OK(launch_tap_copy_slot(dsrc.p, dtaps.p, rows, hidden, taps, 2, nullptr));
  LAUNCH_OK(launch_tap_mean_streams_slot(dhs.p, dtaps.p, rows, hidden, streams, taps, 0, nullptr));
  SYNC_OK();
  std::vector<uint16_t> want(size_t(rows) * taps * hidden, 0x1234);
  for (int r = 0; r < rows; ++r)
    for (int d = 0; d < hidden; ++d) {
      want[(size_t(r) * taps + 2) * hidden + d] = src[size_t(r) * hidden + d];
      float sum = 0.0f;
      for (int s = 0; s < streams; ++s) sum = f_add(sum, h_bf2f(hs[(size_t(r) * streams + s) * hidden + d]));
      want[(size_t(r) * taps + 0) * hidden + d] = h_f2bf(f_div(sum, float(streams)));
    }
  check_bits("tap copy (slot 2) + 4-stream mean (slot 0), slot 1 untouched", dtaps.get(), want);
}

// =============================================================================================
// 6. DFlash2 drafter kernels
// =============================================================================================
static void test_df_rmsnorm_conv() {
  std::printf("[dflash2 rmsnorm + grouped conv]\n");
  Rng g(701);
  const int rows = 16, width = 2048, groups = 128, block = 8;
  const float eps = 1e-6f;
  const std::vector<uint16_t> x = rand_bf16(g, size_t(rows) * width, -3, 3), w = rand_bf16(g, width, 0.5, 1.5);
  DevBuf<uint16_t> dx(x), dw(w), dout(size_t(rows) * width);
  LAUNCH_OK(df::launch_rmsnorm(dx.p, dw.p, dout.p, rows, width, eps, nullptr));
  SYNC_OK();
  std::vector<double> ref(size_t(rows) * width);
  for (int r = 0; r < rows; ++r) {
    double ss = 0;
    for (int i = 0; i < width; ++i) ss += std::pow(double(h_bf2f(x[size_t(r) * width + i])), 2);
    const double inv = 1.0 / std::sqrt(ss / width + eps);
    for (int i = 0; i < width; ++i)
      ref[size_t(r) * width + i] = rb(double(h_bf2f(w[i])) * rb(h_bf2f(x[size_t(r) * width + i]) * inv));
  }
  check_close("rmsnorm (plain weight) vs fp64", to_f(dout.get()), ref, 1e-2, 1e-2);

  const std::vector<uint16_t> dyn = rand_bf16(g, size_t(rows) * 4 * groups, -0.5, 0.5),
                              base = rand_bf16(g, size_t(4) * width, -1.5, 1.5),
                              res = rand_bf16(g, size_t(rows) * width, -2, 2);
  DevBuf<uint16_t> ddyn(dyn), dbase(base), dres(res);
  const int gsz = width / groups;
  for (int side = 0; side < 2; ++side)
    for (int use_res = 0; use_res < 2; ++use_res) {
      LAUNCH_OK(df::launch_grouped_conv(dx.p, ddyn.p, dbase.p, use_res ? dres.p : nullptr, dout.p, rows, width, block,
                                        groups, side, nullptr));
      SYNC_OK();
      std::vector<uint16_t> want(size_t(rows) * width);
      for (int r = 0; r < rows; ++r)
        for (int ch = 0; ch < width; ++ch) {
          const int grp = ch / gsz;
          const uint16_t* d = dyn.data() + size_t(r) * 4 * groups + side * 2 * groups;
          const float c0 = f_rb(f_add(h_bf2f(base[size_t(side) * 2 * width + ch]), h_bf2f(d[grp])));
          const float c1 = f_rb(f_add(h_bf2f(base[size_t(side * 2 + 1) * width + ch]), h_bf2f(d[groups + grp])));
          float y = f_rb(f_mul(c0, h_bf2f(x[size_t(r) * width + ch])));
          if (r % block >= 1) y = f_rb(f_add(y, f_rb(f_mul(c1, h_bf2f(x[size_t(r - 1) * width + ch])))));
          if (use_res) y = f_rb(f_add(y, h_bf2f(res[size_t(r) * width + ch])));
          want[size_t(r) * width + ch] = h_f2bf(y);
        }
      char nm[80];
      std::snprintf(nm, sizeof nm, "grouped_conv side=%d residual=%d (exact)", side, use_res);
      check_bits(nm, dout.get(), want);
    }
}

// Plain RMSNorm + NeoX RoPE of one 128-dim head, rounded like head_norm_rope.
static std::vector<double> ref_head_norm_rope(const uint16_t* src, const uint16_t* w, int pos, double eps,
                                              double theta) {
  double ss = 0;
  for (int d = 0; d < 128; ++d) ss += std::pow(double(h_bf2f(src[d])), 2);
  const double inv = 1.0 / std::sqrt(ss / 128 + eps);
  std::vector<double> n(128), o(128);
  for (int d = 0; d < 128; ++d) n[d] = rb(double(h_bf2f(w[d])) * rb(h_bf2f(src[d]) * inv));
  for (int d = 0; d < 128; ++d) {
    const int i = d % 64;
    const double ang = double(pos) / std::pow(theta, double(2 * i) / 128.0);
    const double rot = d < 64 ? -n[d + 64] : n[d - 64];
    o[d] = rb(rb(n[d] * rb(std::cos(ang))) + rb(rot * rb(std::sin(ang))));
  }
  return o;
}

static void test_df_qkv() {
  std::printf("[dflash2 ctx kv append + block qkv prep]\n");
  Rng g(711);
  const int KVH = 2, QH = 16, HD = 128, ring = 16, rows = 6, pos0 = 13;
  const float eps = 1e-6f, theta = 1e7f;
  const size_t KR = size_t(KVH) * HD;
  const std::vector<uint16_t> kr = rand_bf16(g, rows * KR, -2, 2), vr = rand_bf16(g, rows * KR, -2, 2),
                              kw = rand_bf16(g, HD, 0.5, 1.5), qw = rand_bf16(g, HD, 0.5, 1.5),
                              ring0 = rand_bf16(g, size_t(ring) * KR, -1, 1);
  DevBuf<uint16_t> dkr(kr), dvr(vr), dkw(kw), dqw(qw), kA(ring0), vA(ring0), kB(ring0), vB(ring0);
  DevBuf<int32_t> dpos(std::vector<int32_t>{pos0}), drows(std::vector<int32_t>{4});
  LAUNCH_OK(df::launch_ctx_kv_append(dkr.p, dvr.p, dkw.p, kA.p, vA.p, nullptr, pos0, nullptr, rows, KVH, HD, ring, eps,
                                     theta, nullptr));
  LAUNCH_OK(df::launch_ctx_kv_append(dkr.p, dvr.p, dkw.p, kB.p, vB.p, dpos.p, rows, KVH, HD, ring, eps, theta,
                                     nullptr));
  SYNC_OK();
  const std::vector<uint16_t> ka = kA.get(), va = vA.get();
  check_bits("ctx_kv_append device pos0 == host pos0 (k ring)", kB.get(), ka);
  check_bits("ctx_kv_append device pos0 == host pos0 (v ring)", vB.get(), va);
  std::vector<float> kgot;
  std::vector<double> kref;
  std::vector<uint16_t> vwant = ring0;
  for (int r = 0; r < rows; ++r) {
    const int pos = pos0 + r, slot = pos % ring;
    for (int h = 0; h < KVH; ++h) {
      const std::vector<double> k = ref_head_norm_rope(kr.data() + r * KR + size_t(h) * HD, kw.data(), pos, eps, theta);
      for (int d = 0; d < HD; ++d) {
        kgot.push_back(h_bf2f(ka[(size_t(slot) * KVH + h) * HD + d]));
        kref.push_back(k[d]);
        vwant[(size_t(slot) * KVH + h) * HD + d] = vr[r * KR + size_t(h) * HD + d];
      }
    }
  }
  check_close("ctx_kv_append k (norm + rope, positions 13..18 mod 16)", kgot, kref, 1e-2, 2e-2);
  check_bits("ctx_kv_append v ring (wrapped slots)", va, vwant);
  // Device row limit: rows past *d_rows leave the ring untouched.
  kB.upload(ring0);
  vB.upload(ring0);
  LAUNCH_OK(df::launch_ctx_kv_append(dkr.p, dvr.p, dkw.p, kB.p, vB.p, dpos.p, 0, drows.p, rows, KVH, HD, ring, eps,
                                     theta, nullptr));
  SYNC_OK();
  {
    std::vector<uint16_t> kwant = ring0;
    for (int r = 0; r < 4; ++r) {
      const int slot = (pos0 + r) % ring;
      for (size_t i = 0; i < KR; ++i) kwant[slot * KR + i] = ka[slot * KR + i];
    }
    check_bits("ctx_kv_append d_rows=4 writes only 4 rows", kB.get(), kwant);
  }

  // Draft block q / k / v.
  const int B = 8, anchor = 1000;
  const std::vector<uint16_t> qr = rand_bf16(g, size_t(B) * QH * HD, -2, 2), bkr = rand_bf16(g, size_t(B) * KR, -2, 2),
                              bvr = rand_bf16(g, size_t(B) * KR, -2, 2);
  DevBuf<uint16_t> dqr(qr), dbkr(bkr), dbvr(bvr), dq(size_t(B) * QH * HD), dkb(size_t(B) * KR), dvb(size_t(B) * KR);
  DevBuf<int32_t> danc(std::vector<int32_t>{anchor});
  LAUNCH_OK(df::launch_block_qkv_prep(dqr.p, dbkr.p, dbvr.p, dqw.p, dkw.p, dq.p, dkb.p, dvb.p, danc.p, B, QH, KVH, HD,
                                      eps, theta, nullptr));
  SYNC_OK();
  std::vector<double> qref, kbref;
  for (int r = 0; r < B; ++r) {
    for (int h = 0; h < QH; ++h) {
      const auto v = ref_head_norm_rope(qr.data() + (size_t(r) * QH + h) * HD, qw.data(), anchor + r, eps, theta);
      qref.insert(qref.end(), v.begin(), v.end());
    }
    for (int h = 0; h < KVH; ++h) {
      const auto v = ref_head_norm_rope(bkr.data() + (size_t(r) * KVH + h) * HD, kw.data(), anchor + r, eps, theta);
      kbref.insert(kbref.end(), v.begin(), v.end());
    }
  }
  check_close("block_qkv_prep q (16 heads, pos anchor + r)", to_f(dq.get()), qref, 1e-2, 2e-2);
  check_close("block_qkv_prep k (2 heads)", to_f(dkb.get()), kbref, 1e-2, 2e-2);
  check_bits("block_qkv_prep v copy", dvb.get(), bvr);
}

static void gqa_case(const char* label, int QH, int KVH, int ctx_end, int window, int ring, int causal, uint64_t seed,
                     bool time_it) {
  const int B = 8, HD = 128, G = QH / KVH;
  Rng g(seed);
  const std::vector<uint16_t> q = rand_bf16(g, size_t(B) * QH * HD, -1, 1),
                              kb = rand_bf16(g, size_t(B) * KVH * HD, -1, 1),
                              vb = rand_bf16(g, size_t(B) * KVH * HD, -1, 1),
                              kr = rand_bf16(g, size_t(ring) * KVH * HD, -1, 1),
                              vr = rand_bf16(g, size_t(ring) * KVH * HD, -1, 1);
  // Sharper attention than uniform noise: scale q so scores spread over several units.
  std::vector<uint16_t> qs = q;
  for (auto& v : qs) v = h_f2bf(h_bf2f(v) * 4.0f);
  DevBuf<uint16_t> dq(qs), dkb(kb), dvb(vb), dkr(kr), dvr(vr), dout(size_t(B) * QH * HD);
  DevBuf<float> part(df::sliding_gqa_partial_bytes(B, QH, KVH, HD, window) / sizeof(float));
  DevBuf<int32_t> dctx(std::vector<int32_t>{ctx_end});
  LAUNCH_OK(df::launch_sliding_gqa(dq.p, dkb.p, dvb.p, dkr.p, dvr.p, dout.p, part.p, dctx.p, B, QH, KVH, HD, window,
                                   ring, causal, nullptr));
  SYNC_OK();
  const int lo = ctx_end > ring - 1 ? ctx_end - (ring - 1) : 0;
  std::vector<double> ref(size_t(B) * QH * HD);
  int min_keys = 1 << 30, max_keys = 0;
  for (int r = 0; r < B; ++r) {
    const int pq = ctx_end + r;
    const int row_lo = std::max(lo, pq + 1 > window ? pq + 1 - window : 0);
    for (int h = 0; h < QH; ++h) {
      const int kh = h / G;
      std::vector<const uint16_t*> ks, vs;
      for (int p = row_lo; p < ctx_end; ++p) {
        ks.push_back(kr.data() + (size_t(p % ring) * KVH + kh) * HD);
        vs.push_back(vr.data() + (size_t(p % ring) * KVH + kh) * HD);
      }
      for (int j = 0; j < B; ++j)
        if (!causal || j <= r) {
          ks.push_back(kb.data() + (size_t(j) * KVH + kh) * HD);
          vs.push_back(vb.data() + (size_t(j) * KVH + kh) * HD);
        }
      min_keys = std::min<int>(min_keys, int(ks.size()));
      max_keys = std::max<int>(max_keys, int(ks.size()));
      const uint16_t* qp = qs.data() + (size_t(r) * QH + h) * HD;
      std::vector<double> s(ks.size());
      double m = -INFINITY;
      for (size_t j = 0; j < ks.size(); ++j) {
        double dot = 0;
        for (int d = 0; d < HD; ++d) dot += double(h_bf2f(qp[d])) * h_bf2f(ks[j][d]);
        s[j] = dot / std::sqrt(double(HD));
        m = std::max(m, s[j]);
      }
      double sum = 0;
      for (double& v : s) sum += (v = std::exp(v - m));
      for (int d = 0; d < HD; ++d) {
        double o = 0;
        for (size_t j = 0; j < ks.size(); ++j) o += s[j] * h_bf2f(vs[j][d]);
        ref[(size_t(r) * QH + h) * HD + d] = rb(o / sum);
      }
    }
  }
  char nm[160];
  std::snprintf(nm, sizeof nm, "%s keys/row %d..%d", label, min_keys, max_keys);
  check_close(nm, to_f(dout.get()), ref, 1e-2, 2e-2);
  if (time_it) {
    cudaEvent_t a, b;
    CUDA_OK(cudaEventCreate(&a));
    CUDA_OK(cudaEventCreate(&b));
    const int iters = 50;
    CUDA_OK(cudaEventRecord(a));
    for (int i = 0; i < iters; ++i)
      LAUNCH_OK(df::launch_sliding_gqa(dq.p, dkb.p, dvb.p, dkr.p, dvr.p, dout.p, part.p, dctx.p, B, QH, KVH, HD,
                                       window, ring, causal, nullptr));
    CUDA_OK(cudaEventRecord(b));
    CUDA_OK(cudaEventSynchronize(b));
    float ms = 0.0f;
    CUDA_OK(cudaEventElapsedTime(&ms, a, b));
    std::printf("    sliding_gqa full window: %.1f us / call (attend + merge, target < 25 us)\n", 1000.0 * ms / iters);
    CUDA_OK(cudaEventDestroy(a));
    CUDA_OK(cudaEventDestroy(b));
  }
}

static void test_df_sliding_gqa() {
  std::printf("[dflash2 sliding gqa]\n");
  gqa_case("gqa G=8 causal, short ctx 5", 16, 2, 5, 2048, 2048, 1, 721, false);
  gqa_case("gqa G=8 non-causal, short ctx 5", 16, 2, 5, 2048, 2048, 0, 722, false);
  gqa_case("gqa G=8 causal, empty ctx", 16, 2, 0, 2048, 2048, 1, 723, false);
  gqa_case("gqa G=4 causal, wrapped ring 64 / window 40", 32, 8, 100, 40, 64, 1, 724, false);
  gqa_case("gqa G=4 non-causal, wrapped ring 64 / window 40", 32, 8, 100, 40, 64, 0, 725, false);
  gqa_case("gqa G=8 causal, ring 40 < window 48, wrapped", 16, 2, 100, 48, 40, 1, 726, false);
  gqa_case("gqa G=8 causal, full 2048 window, wrapped", 16, 2, 3000, 2048, 2048, 1, 727, true);
  gqa_case("gqa G=4 non-causal, full 2048 window", 32, 8, 2500, 2048, 2048, 0, 728, false);
}

static void test_df_silu_topk() {
  std::printf("[dflash2 silu_mul + topk16]\n");
  Rng g(731);
  const int n = 3 * 6144;
  const std::vector<uint16_t> gt = rand_bf16(g, n, -6, 6), up = rand_bf16(g, n, -3, 3);
  DevBuf<uint16_t> dg(gt), du(up), dout(n);
  LAUNCH_OK(df::launch_silu_mul(dg.p, du.p, dout.p, n, nullptr));
  SYNC_OK();
  std::vector<double> ref(n);
  for (int i = 0; i < n; ++i) {
    const double x = h_bf2f(gt[i]);
    ref[i] = rb(rb(x * sigm(x)) * h_bf2f(up[i]));
  }
  check_close("silu_mul vs fp64", to_f(dout.get()), ref, 1e-2, 1e-2);

  auto ref_topk = [](const std::vector<uint16_t>& lg, size_t off, int width, int k, std::vector<float>& vals,
                     std::vector<int>& ids) {
    std::vector<int> idx(width);
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int a, int b) {
      const float va = h_bf2f(lg[off + a]), vb = h_bf2f(lg[off + b]);
      return va > vb || (va == vb && a < b);
    });
    for (int j = 0; j < k; ++j) {
      ids.push_back(idx[j]);
      vals.push_back(h_bf2f(lg[off + idx[j]]));
    }
  };
  for (const int width : {248320, 65536}) {
    const int rows = 3;
    std::vector<uint16_t> lg = rand_bf16(g, size_t(rows) * width, -10, 10);
    lg[500] = lg[1000] = lg[width - 1] = h_f2bf(20.0f);  // three-way tie at the top: ascending ids
    lg[size_t(width) + 7] = h_f2bf(-0.0f);
    lg[2 * size_t(width) + 3] = 0x7fc0;  // NaN row -> invalid
    std::vector<uint32_t> sl(width);
    for (int i = 0; i < width; ++i) sl[i] = uint32_t((size_t(i) * 7919u + 13u) % 248320u);
    DevBuf<uint16_t> dl(lg);
    DevBuf<uint32_t> dsl(sl);
    for (const int k : {16, 8}) {
      for (int mapped = 0; mapped < 2; ++mapped) {
        DevBuf<float> dv(size_t(rows) * k);
        DevBuf<uint32_t> di(size_t(rows) * k);
        LAUNCH_OK(df::launch_topk16_bf16(dl.p, mapped ? dsl.p : nullptr, dv.p, di.p, rows, width, k, nullptr));
        SYNC_OK();
        std::vector<float> rv;
        std::vector<int> ri;
        for (int r = 0; r < 2; ++r) ref_topk(lg, size_t(r) * width, width, k, rv, ri);
        std::vector<uint32_t> want_ids;
        for (int id : ri) want_ids.push_back(mapped ? sl[id] : uint32_t(id));
        for (int j = 0; j < k; ++j) {
          rv.push_back(-INFINITY);
          want_ids.push_back(0xffffffffu);
        }
        char nm[96];
        std::snprintf(nm, sizeof nm, "topk%d width=%d %s ids", k, width, mapped ? "shortlist-mapped" : "full");
        check_bits(nm, di.get(), want_ids);
        std::snprintf(nm, sizeof nm, "topk%d width=%d %s values", k, width, mapped ? "shortlist-mapped" : "full");
        check_bits(nm, dv.get(), rv);
      }
    }
  }
}

static void test_df_selector() {
  std::printf("[dflash2 selector walk + draft ids]\n");
  Rng g(741);
  const int slots = 7, rank = 256, top = 16, vocab = 1000, anchor = 42;
  std::vector<float> uv(size_t(slots) * top);
  std::vector<uint32_t> ui(size_t(slots) * top);
  for (int e = 0; e < slots; ++e) {
    std::vector<int> pool(vocab);
    std::iota(pool.begin(), pool.end(), 0);
    for (int i = vocab - 1; i > 0; --i) std::swap(pool[i], pool[g.below(uint32_t(i + 1))]);
    for (int c = 0; c < top; ++c) {
      ui[size_t(e) * top + c] = uint32_t(pool[c]);
      uv[size_t(e) * top + c] = h_bf2f(h_f2bf(float(2.0 - 0.15 * c)));  // descending like top-k
    }
  }
  ui[size_t(3) * top + 1] = 0xffffffffu;  // invalid candidate (non-finite top-k row) is skipped
  const std::vector<uint16_t> h = rand_bf16(g, size_t(slots) * rank, -1, 1),
                              A = rand_bf16(g, size_t(vocab) * rank, -0.5, 0.5),
                              Bc = rand_bf16(g, size_t(vocab) * rank, -0.5, 0.5);
  DevBuf<float> duv(uv);
  DevBuf<uint32_t> dui(ui);
  DevBuf<uint16_t> dh(h), dA(A), dB(Bc);
  DevBuf<int32_t> danc(std::vector<int32_t>{anchor}), dseq(slots + 1);
  for (const float softcap : {0.0f, 3.0f}) {
    LAUNCH_OK(df::launch_selector_walk(duv.p, dui.p, dh.p, dA.p, dB.p, danc.p, dseq.p, slots, rank, top, vocab, softcap,
                                       nullptr));
    SYNC_OK();
    std::vector<int32_t> want = {anchor};
    double min_gap = INFINITY;
    int prev = anchor;
    for (int e = 0; e < slots; ++e) {
      std::vector<double> ah(rank);
      for (int t = 0; t < rank; ++t)
        ah[t] = rb(double(h_bf2f(A[size_t(prev) * rank + t])) * h_bf2f(h[size_t(e) * rank + t]));
      double best = -INFINITY, second = -INFINITY;
      int best_id = -1;
      for (int c = 0; c < top; ++c) {
        const uint32_t cand = ui[size_t(e) * top + c];
        if (cand >= uint32_t(vocab)) continue;
        double s = uv[size_t(e) * top + c];
        for (int t = 0; t < rank; ++t) s += ah[t] * h_bf2f(Bc[size_t(cand) * rank + t]);
        if (softcap > 0) s = softcap * std::tanh(s / softcap);
        if (s > best) {
          second = best;
          best = s;
          best_id = int(cand);
        } else {
          second = std::max(second, s);
        }
      }
      min_gap = std::min(min_gap, best - second);
      want.push_back(best_id);
      prev = best_id;
    }
    char nm[96];
    std::snprintf(nm, sizeof nm, "selector_walk softcap=%g path (min score gap %.3g)", double(softcap), min_gap);
    check_bits(nm, dseq.get(), want);
  }
  LAUNCH_OK(df::launch_selector_walk(nullptr, dui.p, nullptr, nullptr, nullptr, danc.p, dseq.p, slots, rank, top, vocab,
                                     0.0f, nullptr));
  SYNC_OK();
  {
    std::vector<int32_t> want = {anchor};
    for (int e = 0; e < slots; ++e) want.push_back(int32_t(ui[size_t(e) * top]));
    check_bits("selector_walk v1 fallback (unary argmax)", dseq.get(), want);
  }
  const df::Config cfg;
  DevBuf<int32_t> dids(cfg.block_size);
  LAUNCH_OK(df::launch_prepare_draft_ids(danc.p, dids.p, cfg.block_size, cfg.mask_token_id, nullptr));
  SYNC_OK();
  std::vector<int32_t> want(cfg.block_size, cfg.mask_token_id);
  want[0] = anchor;
  check_bits("prepare_draft_ids anchor + 7 x mask(248077)", dids.get(), want);
}

// =============================================================================================
// M4. Online NVFP4 quantization, fused HC injection, chunked GDN prefill, multi-slot decode.
// =============================================================================================
static double gauss(Rng& g) {
  const double u1 = std::max(g.uni(0.0, 1.0), 1e-300), u2 = g.uni(0.0, 1.0);
  return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
}
static float h_bits(uint32_t u) {
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}
static float h_e4m3(uint8_t c) {
  const uint32_t e = (c >> 3) & 15u, m = c & 7u;
  if ((c & 0x7fu) == 0x7fu) return std::nanf("");
  const float v = e == 0u ? float(m) * 0x1p-9f : h_bits(((e + 120u) << 23) | (m << 20));
  return (c & 0x80u) ? -v : v;
}
// RNE, saturating to +-448 (the device __nv_cvt_float_to_fp8(.., __NV_SATFINITE, __NV_E4M3)).
static uint8_t h_f_to_e4m3(float x) {
  if (std::isnan(x)) return 0x7f;
  const uint8_t sign = std::signbit(x) ? 0x80 : 0;
  const float a = std::fabs(x);
  if (a >= 448.0f) return uint8_t(sign | 0x7e);
  int best = 0;
  double bd = 1e300;
  for (int c = 0; c < 0x7f; ++c) {
    const double d = std::fabs(double(a) - double(h_e4m3(uint8_t(c))));
    if (d < bd || (d == bd && (best & 1) && !(c & 1))) {
      bd = d;
      best = c;
    }
  }
  return uint8_t(sign | best);
}
static float h_ue8m0(uint8_t u) { return u == 255 ? 0.0f : (u == 0 ? h_bits(0x00400000u) : h_bits(uint32_t(u) << 23)); }
static uint32_t h_e2m1_mag(float y) {
  return (y > 0.25f) + (y >= 0.75f) + (y > 1.25f) + (y >= 1.75f) + (y > 2.5f) + (y >= 3.5f) + (y > 5.0f);
}
static float h_fp4(uint32_t c) {
  static const float mag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  return (c & 8u) ? -mag[c & 7u] : mag[c & 7u];
}
// CPU ModelOpt NVFP4 quantizer mirroring the device kernel operation for operation.
static void ref_nvfp4(const std::vector<float>& w, float gs, std::vector<uint8_t>& q, std::vector<uint8_t>& sc) {
  const size_t nb = w.size() / 16;
  q.assign(nb * 8, 0);
  sc.assign(nb, 0);
  for (size_t b = 0; b < nb; ++b) {
    float bm = 0.0f;
    for (int i = 0; i < 16; ++i) {
      const float a = std::fabs(w[b * 16 + i]);
      if (a > bm) bm = a;
    }
    const uint8_t code = h_f_to_e4m3(f_div(bm, f_mul(6.0f, gs)));
    sc[b] = code;
    const float denom = f_mul(h_e4m3(code), gs);
    if (!(denom > 0.0f)) continue;
    for (int i = 0; i < 16; ++i) {
      const float v = w[b * 16 + i];
      const uint32_t mag = h_e2m1_mag(f_div(std::fabs(v), denom));
      const uint32_t nib = mag | ((mag != 0u && v < 0.0f) ? 8u : 0u);
      q[b * 8 + i / 2] |= uint8_t(nib << (4 * (i & 1)));
    }
  }
}
static std::vector<float> deq_nvfp4(const std::vector<uint8_t>& q, const std::vector<uint8_t>& sc, float gs) {
  std::vector<float> w(q.size() * 2);
  for (size_t i = 0; i < w.size(); ++i)
    w[i] = h_fp4((q[i / 2] >> (4 * (i & 1))) & 15u) * h_e4m3(sc[i / 16]) * gs;
  return w;
}

struct GemvAgreement {
  double cos, rel_l2;
};
static GemvAgreement agreement(const std::vector<float>& got, const std::vector<double>& ref) {
  double dot = 0, gg = 0, rr = 0, ee = 0;
  for (size_t i = 0; i < got.size(); ++i) {
    dot += got[i] * ref[i];
    gg += double(got[i]) * got[i];
    rr += ref[i] * ref[i];
    ee += (got[i] - ref[i]) * (got[i] - ref[i]);
  }
  return {dot / std::sqrt(gg * rr), std::sqrt(ee / rr)};
}

// Quantizes `wf` (already the exact source values) on the device, checks codes against the CPU
// quantizer, the NVFP4 GEMV against the source-weight reference and rows=8 == 8 x rows=1.
static void nvfp4_case(const char* label, const std::vector<float>& wf, const uint8_t* dsrc, const uint8_t* dsrc_s,
                       bool mxfp8, int n, int k, Rng& g) {
  DevBuf<float> damax(1);
  if (mxfp8) LAUNCH_OK(launch_amax_mxfp8(dsrc, dsrc_s, damax.p, n, k, nullptr));
  else LAUNCH_OK(launch_amax_bf16(reinterpret_cast<const uint16_t*>(dsrc), damax.p, (long long)n * k, nullptr));
  SYNC_OK();
  float ref_amax = 0.0f;
  for (float v : wf) ref_amax = std::max(ref_amax, std::fabs(v));
  const float amax = damax.get()[0];
  char nm[128];
  std::snprintf(nm, sizeof nm, "%s amax == CPU (%.6g)", label, double(ref_amax));
  check_bits(nm, std::vector<float>{amax}, std::vector<float>{ref_amax});
  const float gs = amax > 0.0f ? amax / (448.0f * 6.0f) : 1.0f;

  DevBuf<uint8_t> dq(size_t(n) * k / 2), ds(size_t(n) * k / 16);
  if (mxfp8) LAUNCH_OK(launch_quantize_nvfp4_mxfp8(dsrc, dsrc_s, dq.p, ds.p, gs, n, k, nullptr));
  else LAUNCH_OK(launch_quantize_nvfp4_bf16(reinterpret_cast<const uint16_t*>(dsrc), dq.p, ds.p, gs, n, k, nullptr));
  SYNC_OK();
  std::vector<uint8_t> rq, rs;
  ref_nvfp4(wf, gs, rq, rs);
  std::snprintf(nm, sizeof nm, "%s E2M1 codes == CPU ModelOpt quantizer", label);
  check_bits(nm, dq.get(), rq);
  std::snprintf(nm, sizeof nm, "%s E4M3 block scales == CPU", label);
  check_bits(nm, ds.get(), rs);

  // Weight-space SNR of the round trip.
  {
    const std::vector<float> back = deq_nvfp4(rq, rs, gs);
    double num = 0, den = 0;
    for (size_t i = 0; i < wf.size(); ++i) {
      num += double(back[i] - wf[i]) * (back[i] - wf[i]);
      den += double(wf[i]) * wf[i];
    }
    std::printf("    %-52s rel RMS %.4f (SQNR %.2f dB)\n", label, std::sqrt(num / den), 10.0 * std::log10(den / num));
  }

  const int R = 8;
  const std::vector<uint16_t> x = rand_bf16(g, size_t(R) * k, -1, 1);
  DevBuf<uint16_t> dx(x), dy(size_t(R) * n), dy1(size_t(R) * n);
  DevBuf<float> dyf(size_t(R) * n);
  Weight wt;
  wt.format = WeightFormat::NVFP4;
  wt.weight = dq.p;
  wt.scale = ds.p;
  wt.global_scale = gs;
  LAUNCH_OK(launch_gemv(wt, dx.p, dy.p, dyf.p, R, n, k, nullptr));
  for (int r = 0; r < R; ++r)
    LAUNCH_OK(launch_gemv(wt, dx.p + size_t(r) * k, dy1.p + size_t(r) * n, nullptr, 1, n, k, nullptr));
  SYNC_OK();
  std::vector<double> ref(size_t(R) * n);
  for (int r = 0; r < R; ++r)
    for (int j = 0; j < n; ++j) {
      double acc = 0;
      for (int i = 0; i < k; ++i) acc += double(h_bf2f(x[size_t(r) * k + i])) * wf[size_t(j) * k + i];
      ref[size_t(r) * n + j] = acc;
    }
  const GemvAgreement ag = agreement(dyf.get(), ref);
  std::printf("    %-52s cos %.5f  rel L2 %.4f\n", label, ag.cos, ag.rel_l2);
  BF_REQUIRE(ag.cos > 0.995, "%s: cosine %.5f <= 0.995", label, ag.cos);
  BF_REQUIRE(ag.rel_l2 < 0.10, "%s: rel L2 %.4f >= 0.10", label, ag.rel_l2);
  std::snprintf(nm, sizeof nm, "%s NVFP4 gemv rows=8 == 8 x rows=1", label);
  check_bits(nm, dy.get(), dy1.get());
}

// Random MXFP8 matrix: Gaussian values encoded to E4M3 under random UE8M0 block exponents.
static void make_mxfp8(Rng& g, int n, int k, std::vector<uint8_t>& w, std::vector<uint8_t>& s, std::vector<float>& wf) {
  w.resize(size_t(n) * k);
  s.resize(size_t(n) * k / 32);
  wf.resize(w.size());
  for (size_t b = 0; b < s.size(); ++b) {
    s[b] = uint8_t(127 - 12 + g.below(5));  // 2^-12 .. 2^-8
    for (int i = 0; i < 32; ++i) {
      const uint8_t c = h_f_to_e4m3(float(gauss(g) * 64.0));
      w[b * 32 + i] = c;
      wf[b * 32 + i] = f_mul(h_e4m3(c), h_ue8m0(s[b]));
    }
  }
}

static void test_nvfp4_quant() {
  std::printf("[online NVFP4 quantization: BF16 / MXFP8 -> ModelOpt NVFP4]\n");
  Rng g(901);
  {
    const int n = 384, k = 2048;
    std::vector<uint16_t> w(size_t(n) * k);
    for (auto& v : w) v = h_f2bf(float(gauss(g) * 0.02));
    DevBuf<uint16_t> dw(w);
    nvfp4_case("bf16 gaussian 384x2048", to_f(w), reinterpret_cast<const uint8_t*>(dw.p), nullptr, false, n, k, g);
  }
  {
    const int n = 256, k = 4096;
    std::vector<uint8_t> w, s;
    std::vector<float> wf;
    make_mxfp8(g, n, k, w, s, wf);
    DevBuf<uint8_t> dw(w), ds(s);
    nvfp4_case("mxfp8 gaussian 256x4096", wf, dw.p, ds.p, true, n, k, g);
  }
  {  // degenerate input: an all-zero matrix quantizes to zeros with global scale 1
    const int n = 16, k = 32;
    DevBuf<uint16_t> dw(size_t(n) * k);
    DevBuf<float> damax(1);
    LAUNCH_OK(launch_amax_bf16(dw.p, damax.p, (long long)n * k, nullptr));
    DevBuf<uint8_t> dq(size_t(n) * k / 2), ds(size_t(n) * k / 16);
    dq.set(0xff);
    LAUNCH_OK(launch_quantize_nvfp4_bf16(dw.p, dq.p, ds.p, 1.0f, n, k, nullptr));
    SYNC_OK();
    BF_REQUIRE(damax.get()[0] == 0.0f, "zero matrix amax %g", double(damax.get()[0]));
    check_bits("all-zero bf16 -> zero codes", dq.get(), std::vector<uint8_t>(size_t(n) * k / 2, 0));
  }
}

static void test_nvfp4_uploader() {
  std::printf("[ParallelUploader::upload_and_quantize_nvfp4_batch]\n");
  Rng g(907);
  const int n1 = 600, k1 = 2048, n2 = 300, k2 = 4096;
  std::vector<uint16_t> w1(size_t(n1) * k1);
  for (auto& v : w1) v = h_f2bf(float(gauss(g) * 0.03));
  std::vector<uint8_t> w2, s2;
  std::vector<float> wf2;
  make_mxfp8(g, n2, k2, w2, s2, wf2);
  DevBuf<uint8_t> q1(size_t(n1) * k1 / 2), sc1(size_t(n1) * k1 / 16), q2(size_t(n2) * k2 / 2),
      sc2(size_t(n2) * k2 / 16);
  float gs1 = 0.0f, gs2 = 0.0f;
  std::vector<bf::Nvfp4QuantJob> jobs(2);
  jobs[0].host_src = w1.data();
  jobs[0].dev_q = q1.p;
  jobs[0].dev_scale = sc1.p;
  jobs[0].out_global_scale = &gs1;
  jobs[0].n = n1;
  jobs[0].k = k1;
  jobs[1].is_mxfp8 = true;
  jobs[1].host_src = w2.data();
  jobs[1].host_scale = s2.data();
  jobs[1].dev_q = q2.p;
  jobs[1].dev_scale = sc2.p;
  jobs[1].out_global_scale = &gs2;
  jobs[1].n = n2;
  jobs[1].k = k2;
  bf::ParallelUploader up;
  std::string err;
  // 2 MiB chunks -> 1 MiB device stages: several row strips per matrix.
  BF_REQUIRE(up.init(4, 2u << 20, err), "init: %s", err.c_str());
  BF_REQUIRE(up.upload_and_quantize_nvfp4_batch(jobs, err), "upload_and_quantize_nvfp4_batch: %s", err.c_str());
  up.shutdown();

  // Reference: whole-matrix device amax + quantization.
  DevBuf<uint16_t> dw1(w1);
  DevBuf<uint8_t> dw2(w2), ds2(s2), rq1(q1.n), rs1(sc1.n), rq2(q2.n), rs2(sc2.n);
  DevBuf<float> a1(1), a2(1);
  LAUNCH_OK(launch_amax_bf16(dw1.p, a1.p, (long long)n1 * k1, nullptr));
  LAUNCH_OK(launch_amax_mxfp8(dw2.p, ds2.p, a2.p, n2, k2, nullptr));
  SYNC_OK();
  const float rg1 = a1.get()[0] / (448.0f * 6.0f), rg2 = a2.get()[0] / (448.0f * 6.0f);
  check_bits("uploader bf16 global_scale == amax/2688 (device amax)", std::vector<float>{gs1}, std::vector<float>{rg1});
  check_bits("uploader mxfp8 global_scale == amax/2688 (device amax)", std::vector<float>{gs2},
             std::vector<float>{rg2});
  LAUNCH_OK(launch_quantize_nvfp4_bf16(dw1.p, rq1.p, rs1.p, rg1, n1, k1, nullptr));
  LAUNCH_OK(launch_quantize_nvfp4_mxfp8(dw2.p, ds2.p, rq2.p, rs2.p, rg2, n2, k2, nullptr));
  SYNC_OK();
  check_bits("uploader bf16 strips q == whole-matrix quantize", q1.get(), rq1.get());
  check_bits("uploader bf16 strips scale == whole-matrix quantize", sc1.get(), rs1.get());
  check_bits("uploader mxfp8 strips q == whole-matrix quantize", q2.get(), rq2.get());
  check_bits("uploader mxfp8 strips scale == whole-matrix quantize", sc2.get(), rs2.get());
}

// ---------------------------------------------------------------------------------------------
static float time_ms(cudaStream_t st, int iters, const std::function<void()>& fn) {
  cudaEvent_t a, b;
  CUDA_OK(cudaEventCreate(&a));
  CUDA_OK(cudaEventCreate(&b));
  for (int i = 0; i < 3; ++i) fn();
  CUDA_OK(cudaEventRecord(a, st));
  for (int i = 0; i < iters; ++i) fn();
  CUDA_OK(cudaEventRecord(b, st));
  CUDA_OK(cudaEventSynchronize(b));
  float ms = 0.0f;
  CUDA_OK(cudaEventElapsedTime(&ms, a, b));
  CUDA_OK(cudaEventDestroy(a));
  CUDA_OK(cudaEventDestroy(b));
  return ms / float(iters);
}

static void test_hc_fused() {
  std::printf("[HC: fused inject+act, vectorized norm_streams / mix_gated]\n");
  Rng g(911);
  const int R = 8, D = 2048, S = 4, W = D * S;
  const float eps = 1e-6f;
  const std::vector<uint16_t> normed = rand_bf16(g, size_t(R) * W, -2, 2), wi = rand_bf16(g, size_t(S) * W, -0.05, 0.05);
  DevBuf<uint16_t> dn(normed), dwi(wi), dout(size_t(R) * S), dout1(size_t(R) * S), draw(size_t(R) * S),
      dold(size_t(R) * S);
  LAUNCH_OK(launch_hc_fused_inject_act(dn.p, dwi.p, dout.p, R, W, S, nullptr));
  for (int r = 0; r < R; ++r)
    LAUNCH_OK(launch_hc_fused_inject_act(dn.p + size_t(r) * W, dwi.p, dout1.p + size_t(r) * S, 1, W, S, nullptr));
  LAUNCH_OK(launch_gemv_bf16(dn.p, dwi.p, draw.p, nullptr, R, S, W, nullptr));
  LAUNCH_OK(launch_hc_act(draw.p, dold.p, (long long)R * S, S, 1, nullptr));
  SYNC_OK();
  check_bits("hc_fused_inject_act rows=8 == 8 x rows=1", dout.get(), dout1.get());
  std::vector<double> ref(size_t(R) * S);
  for (int r = 0; r < R; ++r)
    for (int s = 0; s < S; ++s) {
      double acc = 0;
      for (int i = 0; i < W; ++i) acc += double(h_bf2f(normed[size_t(r) * W + i])) * h_bf2f(wi[size_t(s) * W + i]);
      ref[size_t(r) * S + s] = 2.0 * sigm(rb(rb(acc) / S));
    }
  check_close("hc_fused_inject_act vs fp64 2*sigmoid(dot/4)", to_f(dout.get()), ref, 1e-2, 1e-2);
  {
    const std::vector<uint16_t> a = dout.get(), b = dold.get();
    int diff = 0;
    double worst = 0;
    for (size_t i = 0; i < a.size(); ++i) {
      diff += a[i] != b[i];
      worst = std::max(worst, std::fabs(double(h_bf2f(a[i])) - h_bf2f(b[i])));
    }
    std::printf("    %-52s %d/%zu differ, max |diff| %.3g\n", "fused vs gemv_bf16 + hc_act (old 2-kernel path)", diff,
                a.size(), worst);
    BF_REQUIRE(worst <= 0.016, "fused vs old path differs by %.4g (> 1 bf16 ulp at 2)", worst);
  }

  // hc_norm_streams (vectorized): fp64 reference, rows invariance, alignment invariance.
  const std::vector<uint16_t> h = rand_bf16(g, size_t(R) * W + 8, -3, 3), nw = rand_bf16(g, size_t(W) + 8, -0.5, 0.5);
  DevBuf<uint16_t> dh(h), dnw(nw), dy(size_t(R) * W + 8), dy1(size_t(R) * W + 8), dyu(size_t(R) * W + 8);
  LAUNCH_OK(launch_hc_norm_streams(dh.p, dnw.p, dy.p, R, D, S, eps, 1, nullptr));
  LAUNCH_OK(launch_hc_norm_streams(dh.p, dnw.p, dy1.p, 1, D, S, eps, 1, nullptr));
  // Unaligned copies (scalar loads, same element ownership).
  DevBuf<uint16_t> dhu(size_t(R) * W + 8), dnwu(size_t(W) + 8);
  CUDA_OK(cudaMemcpy(dhu.p + 1, dh.p, size_t(R) * W * 2, cudaMemcpyDeviceToDevice));
  CUDA_OK(cudaMemcpy(dnwu.p + 1, dnw.p, size_t(W) * 2, cudaMemcpyDeviceToDevice));
  LAUNCH_OK(launch_hc_norm_streams(dhu.p + 1, dnwu.p + 1, dyu.p + 1, R, D, S, eps, 1, nullptr));
  SYNC_OK();
  {
    std::vector<double> rf(size_t(R) * W);
    for (int r = 0; r < R; ++r)
      for (int s = 0; s < S; ++s) {
        double ss = 0;
        const size_t base = (size_t(r) * S + s) * D;
        for (int d = 0; d < D; ++d) ss += double(h_bf2f(h[base + d])) * h_bf2f(h[base + d]);
        const double rinv = 1.0 / std::sqrt(ss / D + eps);
        for (int d = 0; d < D; ++d) rf[base + d] = h_bf2f(h[base + d]) * rinv * (1.0 + h_bf2f(nw[size_t(s) * D + d]));
      }
    const std::vector<uint16_t> y = dy.get(), yu = dyu.get();
    check_close("hc_norm_streams (uint4) vs fp64", to_f(slice(y, 0, size_t(R) * W)), rf, 1e-3, 8e-3);
    check_bits("hc_norm_streams rows=1 == row 0 of rows=8", slice(dy1.get(), 0, W), slice(y, 0, W));
    check_bits("hc_norm_streams unaligned (scalar) == uint4 path", slice(yu, 1, size_t(R) * W),
               slice(y, 0, size_t(R) * W));
  }
  // hc_mix_gated: vector kernel == scalar kernel (forced through an unaligned output).
  const std::vector<uint16_t> upv = rand_bf16(g, size_t(R) * W, -4, 4);
  DevBuf<uint16_t> dup(upv), dmix(size_t(R) * D), dmixu(size_t(R) * D + 8);
  LAUNCH_OK(launch_hc_mix_gated(dy.p, dup.p, dmix.p, R, D, S, nullptr));
  LAUNCH_OK(launch_hc_mix_gated(dy.p, dup.p, dmixu.p + 1, R, D, S, nullptr));
  SYNC_OK();
  check_bits("hc_mix_gated uint4 kernel == scalar kernel", dmix.get(), slice(dmixu.get(), 1, size_t(R) * D));

  // Timing (80 HC calls / round at rows = 8).
  cudaStream_t st;
  CUDA_OK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  const float t_old = time_ms(st, 200, [&] {
    launch_gemv_bf16(dn.p, dwi.p, draw.p, nullptr, R, S, W, st);
    launch_hc_act(draw.p, dold.p, (long long)R * S, S, 1, st);
  });
  const float t_new = time_ms(st, 200, [&] { launch_hc_fused_inject_act(dn.p, dwi.p, dout.p, R, W, S, st); });
  const float t_norm = time_ms(st, 200, [&] { launch_hc_norm_streams(dh.p, dnw.p, dy.p, R, D, S, eps, 1, st); });
  const float t_mix = time_ms(st, 200, [&] { launch_hc_mix_gated(dy.p, dup.p, dmix.p, R, D, S, st); });
  std::printf("    timing rows=8: inject gemv+act %.2f us -> fused %.2f us; norm_streams %.2f us; mix_gated %.2f us\n",
              t_old * 1e3f, t_new * 1e3f, t_norm * 1e3f, t_mix * 1e3f);
  std::printf("    x80 calls/round: inject %.3f -> %.3f ms; norm+mix %.3f ms\n", t_old * 80, t_new * 80,
              (t_norm + t_mix) * 80);
  CUDA_OK(cudaStreamDestroy(st));
}

// ---------------------------------------------------------------------------------------------
static void gdn_prefill_case(int rows, bool timing, bool fp64_ref) {
  Rng g(1000 + rows);
  const int NK = 16, NV = 32, C = 2 * NK * 128 + NV * 128, NVD = NV * 128;
  const float eps = 1e-6f;
  const std::vector<uint16_t> qkv = rand_bf16(g, size_t(rows) * C, -1, 1), z = rand_bf16(g, size_t(rows) * NVD, -2, 2),
                              b = rand_bf16(g, size_t(rows) * NV, -2, 2), a = rand_bf16(g, size_t(rows) * NV, -2, 2),
                              tail0 = rand_bf16(g, size_t(3) * C, -1, 1), cw = rand_bf16(g, size_t(C) * 4, -0.5, 0.5),
                              nw = rand_bf16(g, 128, 0.5, 1.5);
  const std::vector<float> alog = rand_f32(g, NV, -1.0, 0.5), dtb = rand_f32(g, NV, -1.0, 1.0),
                           st0 = rand_f32(g, size_t(NV) * 128 * 128, -0.1, 0.1);
  DevBuf<uint16_t> dqkv(qkv), dz(z), db(b), da(a), dcw(cw), dnw(nw), tailS(tail0), tailP(tail0),
      outS(size_t(rows) * NVD), outP(size_t(rows) * NVD);
  DevBuf<float> dalog(alog), ddtb(dtb), stS(st0), stP(st0);
  DevBuf<uint8_t> ws(gdn_prefill_workspace_bytes(rows, NK, NV));
  LAUNCH_OK(launch_gdn_step(dqkv.p, dz.p, db.p, da.p, tailS.p, dcw.p, dalog.p, ddtb.p, dnw.p, eps, stS.p, nullptr,
                            outS.p, rows, NK, NV, 1, 0, nullptr));
  LAUNCH_OK(launch_gdn_prefill(dqkv.p, dz.p, db.p, da.p, tailP.p, dcw.p, dalog.p, ddtb.p, dnw.p, eps, stP.p, outP.p,
                               ws.p, rows, NK, NV, 1, 0, nullptr));
  SYNC_OK();
  char nm[112];
  const std::vector<uint16_t> o1 = outS.get(), o2 = outP.get();
  // Direct comparison with the sequential kernel.
  {
    double worst = 0;
    size_t over = 0;
    for (size_t i = 0; i < o1.size(); ++i) {
      const double e = std::fabs(double(h_bf2f(o1[i])) - h_bf2f(o2[i]));
      worst = std::max(worst, e);
      over += e >= 5e-3;
    }
    std::printf("    gdn_prefill rows=%-4d out vs gdn_step: max|err| %.3g, %zu/%zu elements >= 5e-3\n", rows, worst, over,
                o1.size());
  }
  // FP64 reference of the recurrence (BF16 rounding at the kernel's points): the chunked kernel must
  // be as accurate as the sequential one (BF16 ulps vs FP64).
  if (fp64_ref) {
    const int D = 128;
    std::vector<double> ref(size_t(rows) * NVD);
    for (int hv = 0; hv < NV; ++hv) {
      const int hk = hv / (NV / NK);
      std::vector<double> S(size_t(D) * D);
      for (size_t i = 0; i < S.size(); ++i) S[i] = st0[size_t(hv) * D * D + i];
      for (int r = 0; r < rows; ++r) {
        auto act = [&](int c) {
          double acc = 0;
          for (int tap = 0; tap < 4; ++tap) {
            const int at = r + tap;
            const double x = at < 3 ? h_bf2f(tail0[size_t(at) * C + c]) : h_bf2f(qkv[size_t(at - 3) * C + c]);
            acc += double(h_bf2f(cw[size_t(c) * 4 + tap])) * x;
          }
          return rb(acc / (1.0 + std::exp(-acc)));
        };
        std::vector<double> q(D), k(D), v(D);
        double qs = 0, ks = 0;
        for (int d = 0; d < D; ++d) {
          q[d] = act(hk * D + d);
          k[d] = act(NK * D + hk * D + d);
          v[d] = act(2 * NK * D + hv * D + d);
          qs += q[d] * q[d];
          ks += k[d] * k[d];
        }
        const double qi = 1.0 / std::sqrt(qs + 1e-6) / std::sqrt(double(D)), ki = 1.0 / std::sqrt(ks + 1e-6);
        for (int d = 0; d < D; ++d) q[d] *= qi, k[d] *= ki;
        const double av = h_bf2f(a[size_t(r) * NV + hv]) + dtb[hv];
        const double g = std::exp(-std::exp(double(alog[hv])) * (av > 20 ? av : std::log1p(std::exp(av))));
        const double beta = rb(sigm(h_bf2f(b[size_t(r) * NV + hv])));
        std::vector<double> o(D);
        for (int j = 0; j < D; ++j) {
          double kv = 0;
          for (int i = 0; i < D; ++i) kv += (S[size_t(j) * D + i] *= g) * k[i];
          const double dl = (v[j] - kv) * beta;
          double oj = 0;
          for (int i = 0; i < D; ++i) {
            S[size_t(j) * D + i] += k[i] * dl;
            oj += S[size_t(j) * D + i] * q[i];
          }
          o[j] = rb(oj);
        }
        double ss = 0;
        for (int j = 0; j < D; ++j) ss += o[j] * o[j];
        const double rinv = 1.0 / std::sqrt(ss / D + eps);
        for (int j = 0; j < D; ++j) {
          const double yn = rb(rb(o[j] * rinv) * h_bf2f(nw[j]));
          ref[size_t(r) * NVD + hv * D + j] = rb(yn * sigm(h_bf2f(z[size_t(r) * NVD + hv * D + j])));
        }
      }
    }
    double m1 = 0, m2 = 0, r1 = 0, r2 = 0, rr = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
      const double e1 = h_bf2f(o1[i]) - ref[i], e2 = h_bf2f(o2[i]) - ref[i];
      m1 = std::max(m1, std::fabs(e1));
      m2 = std::max(m2, std::fabs(e2));
      r1 += e1 * e1;
      r2 += e2 * e2;
      rr += ref[i] * ref[i];
    }
    std::printf("    gdn rows=%-4d out vs FP64: gdn_step max %.3g rel-L2 %.3g | gdn_prefill max %.3g rel-L2 %.3g\n", rows, m1,
                std::sqrt(r1 / rr), m2, std::sqrt(r2 / rr));
    std::snprintf(nm, sizeof nm, "gdn_prefill rows=%d out as accurate as gdn_step vs FP64", rows);
    // Max error no worse than the sequential kernel's; relative L2 at the BF16 rounding floor.
    BF_REQUIRE(m2 <= m1 + 1e-6 && std::sqrt(r2 / rr) < 5e-4, "%s: max %.4g vs %.4g, rel-L2 %.3g", nm, m2, m1,
               std::sqrt(r2 / rr));
  }
  {
    const std::vector<float> s1 = stS.get(), s2 = stP.get();
    double worst = 0;
    for (size_t i = 0; i < s1.size(); ++i) worst = std::max(worst, double(std::fabs(s1[i] - s2[i])));
    std::printf("    gdn_prefill rows=%-4d state: max|err| %.3g\n", rows, worst);
    BF_REQUIRE(worst < 5e-3, "gdn_prefill rows=%d state max err %.4g >= 5e-3", rows, worst);
  }
  std::snprintf(nm, sizeof nm, "gdn_prefill rows=%d conv_tail == gdn_step", rows);
  check_bits(nm, tailP.get(), tailS.get());
  if (timing) {
    cudaStream_t st;
    CUDA_OK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    const float ts = time_ms(st, 5, [&] {
      launch_gdn_step(dqkv.p, dz.p, db.p, da.p, tailS.p, dcw.p, dalog.p, ddtb.p, dnw.p, eps, stS.p, nullptr, outS.p,
                      rows, NK, NV, 1, 0, st);
    });
    const float tp = time_ms(st, 5, [&] {
      launch_gdn_prefill(dqkv.p, dz.p, db.p, da.p, tailP.p, dcw.p, dalog.p, ddtb.p, dnw.p, eps, stP.p, outP.p, ws.p,
                         rows, NK, NV, 1, 0, st);
    });
    std::printf("    timing rows=%d (one layer): gdn_step %.3f ms -> gdn_prefill %.3f ms (%.1fx); 30 layers %.1f -> %.1f ms\n",
                rows, ts, tp, ts / tp, ts * 30, tp * 30);
    CUDA_OK(cudaStreamDestroy(st));
  }
}

static void test_gdn_prefill() {
  std::printf("[chunked WY GDN prefill vs sequential gdn_step]\n");
  gdn_prefill_case(130, false, true);
  gdn_prefill_case(64, false, true);
  gdn_prefill_case(5, false, true);
  gdn_prefill_case(512, true, false);
}

// ---------------------------------------------------------------------------------------------
static void test_batched_slots() {
  std::printf("[multi-slot batched decode, batch = 4]\n");
  const int B = 4;
  // --- GDN
  {
    Rng g(1101);
    const int NK = 16, NV = 32, C = 2 * NK * 128 + NV * 128, NVD = NV * 128;
    const size_t SN = size_t(NV) * 128 * 128;
    const float eps = 1e-6f;
    const std::vector<uint16_t> qkv = rand_bf16(g, size_t(B) * C, -1, 1), z = rand_bf16(g, size_t(B) * NVD, -2, 2),
                                b = rand_bf16(g, size_t(B) * NV, -2, 2), a = rand_bf16(g, size_t(B) * NV, -2, 2),
                                cw = rand_bf16(g, size_t(C) * 4, -0.5, 0.5), nw = rand_bf16(g, 128, 0.5, 1.5);
    const std::vector<float> alog = rand_f32(g, NV, -1.0, 0.5), dtb = rand_f32(g, NV, -1.0, 1.0);
    DevBuf<uint16_t> dqkv(qkv), dz(z), db(b), da(a), dcw(cw), dnw(nw), outB(size_t(B) * NVD), outS(size_t(B) * NVD);
    DevBuf<float> dalog(alog), ddtb(dtb);
    std::vector<std::vector<uint16_t>> tails(B);
    std::vector<std::vector<float>> states(B);
    std::vector<DevBuf<uint16_t>*> tB, tS;
    std::vector<DevBuf<float>*> sB, sS;
    std::vector<uint16_t*> tp;
    std::vector<float*> sp;
    for (int r = 0; r < B; ++r) {
      tails[r] = rand_bf16(g, size_t(3) * C, -1, 1);
      states[r] = rand_f32(g, SN, -0.1, 0.1);
      tB.push_back(new DevBuf<uint16_t>(tails[r]));
      tS.push_back(new DevBuf<uint16_t>(tails[r]));
      sB.push_back(new DevBuf<float>(states[r]));
      sS.push_back(new DevBuf<float>(states[r]));
      tp.push_back(tB.back()->p);
      sp.push_back(sB.back()->p);
    }
    DevBuf<uint16_t*> dtp(tp);
    DevBuf<float*> dsp(sp);
    LAUNCH_OK(launch_gdn_step_batched(dqkv.p, dz.p, db.p, da.p, dtp.p, dcw.p, dalog.p, ddtb.p, dnw.p, eps, dsp.p, outB.p,
                                      B, NK, NV, 1, 0, nullptr));
    for (int r = 0; r < B; ++r)
      LAUNCH_OK(launch_gdn_step(dqkv.p + size_t(r) * C, dz.p + size_t(r) * NVD, db.p + size_t(r) * NV,
                                da.p + size_t(r) * NV, tS[r]->p, dcw.p, dalog.p, ddtb.p, dnw.p, eps, sS[r]->p, nullptr,
                                outS.p + size_t(r) * NVD, 1, NK, NV, 1, 0, nullptr));
    SYNC_OK();
    check_bits("gdn_step_batched out == 4 x gdn_step(rows=1)", outB.get(), outS.get());
    std::vector<float> a1, a2;
    std::vector<uint16_t> b1, b2;
    for (int r = 0; r < B; ++r) {
      const auto x1 = sB[r]->get(), x2 = sS[r]->get();
      a1.insert(a1.end(), x1.begin(), x1.end());
      a2.insert(a2.end(), x2.begin(), x2.end());
      const auto y1 = tB[r]->get(), y2 = tS[r]->get();
      b1.insert(b1.end(), y1.begin(), y1.end());
      b2.insert(b2.end(), y2.begin(), y2.end());
    }
    check_bits("gdn_step_batched per-slot states == single-slot", a1, a2);
    check_bits("gdn_step_batched per-slot conv tails == single-slot", b1, b2);
    for (int r = 0; r < B; ++r) delete tB[r], delete tS[r], delete sB[r], delete sS[r];
  }
  // --- QSA
  {
    QsaConfig c;
    const int max_ctx = 2080;
    const int H = c.heads, KV = c.kv_heads, D = c.head_dim, IH = c.index_heads, ID = c.index_head_dim;
    const size_t QG = size_t(H) * 2 * D, KN = size_t(KV) * D, IQK = size_t(IH + 1) * ID, OUT = size_t(H) * D;
    const size_t KC = size_t(KV) * max_ctx * D, IC = size_t(max_ctx) * ID;
    Rng g(1201);
    const std::vector<uint16_t> qg = rand_bf16(g, B * QG, -3, 3), kn = rand_bf16(g, B * KN, -2, 2),
                                vn = rand_bf16(g, B * KN, -2, 2), iqk = rand_bf16(g, B * IQK, -2, 2);
    const std::vector<uint16_t> qw = rand_bf16(g, D, -0.3, 0.3), kw = rand_bf16(g, D, -0.3, 0.3),
                                iqw = rand_bf16(g, ID, -0.3, 0.3), ikw = rand_bf16(g, ID, -0.3, 0.3);
    DevBuf<uint16_t> dqg(qg), dkn(kn), dvn(vn), diqk(iqk), dqw(qw), dkw(kw), diqw(iqw), dikw(ikw), oB(B * OUT),
        oS(B * OUT);
    const std::vector<int32_t> pos = {12, 700, 2060, 2079};
    std::vector<DevBuf<uint16_t>*> owned;
    std::vector<uint16_t*> kt, vt, it;
    std::vector<DevBuf<uint16_t>*> kS, vS, iS;
    for (int r = 0; r < B; ++r) {
      const auto k0 = rand_bf16(g, KC, -1.5, 1.5), v0 = rand_bf16(g, KC, -1.5, 1.5), i0 = rand_bf16(g, IC, -1.5, 1.5);
      for (auto* v : {&k0, &v0, &i0}) owned.push_back(new DevBuf<uint16_t>(*v));
      kt.push_back(owned[owned.size() - 3]->p);
      vt.push_back(owned[owned.size() - 2]->p);
      it.push_back(owned[owned.size() - 1]->p);
      kS.push_back(new DevBuf<uint16_t>(k0));
      vS.push_back(new DevBuf<uint16_t>(v0));
      iS.push_back(new DevBuf<uint16_t>(i0));
    }
    DevBuf<uint16_t*> dkt(kt), dvt(vt), dit(it);
    DevBuf<int32_t> dpos(pos), dp1(1);
    DevBuf<uint8_t> wsB(qsa_workspace_bytes(B, max_ctx, c)), ws1(qsa_workspace_bytes(1, max_ctx, c));
    LAUNCH_OK(launch_qsa_decode_batched(dqg.p, dkn.p, dvn.p, diqk.p, dqw.p, dkw.p, diqw.p, dikw.p, dkt.p, dvt.p, dit.p,
                                        oB.p, wsB.p, dpos.p, B, max_ctx, c, nullptr));
    for (int r = 0; r < B; ++r) {
      dp1.upload(std::vector<int32_t>{pos[r]});
      LAUNCH_OK(launch_qsa_decode_devpos(dqg.p + r * QG, dkn.p + r * KN, dvn.p + r * KN, diqk.p + r * IQK, dqw.p, dkw.p,
                                         diqw.p, dikw.p, kS[r]->p, vS[r]->p, iS[r]->p, oS.p + r * OUT, ws1.p, dp1.p,
                                         max_ctx, c, nullptr));
      SYNC_OK();
    }
    SYNC_OK();
    check_bits("qsa_decode_batched out (pos 12/700/2060/2079) == devpos", oB.get(), oS.get());
    std::vector<uint16_t> c1, c2;
    for (int r = 0; r < B; ++r) {
      for (auto* p : {owned[3 * r], owned[3 * r + 1], owned[3 * r + 2]}) {
        const auto t = p->get();
        c1.insert(c1.end(), t.begin(), t.end());
      }
      for (auto* p : {kS[r], vS[r], iS[r]}) {
        const auto t = p->get();
        c2.insert(c2.end(), t.begin(), t.end());
      }
    }
    check_bits("qsa_decode_batched per-slot k/v/idx caches == devpos", c1, c2);
    for (auto* p : owned) delete p;
    for (int r = 0; r < B; ++r) delete kS[r], delete vS[r], delete iS[r];
  }
  // --- PLE
  {
    Rng g(1301);
    const int heads = 4, hd = 64, max_n = 3, n_shards = 2, emb = heads * hd;
    const long long rps = 1000;
    const int S = 4, D = 64, taps = 4, dil = 2, w = S * D, nt = (taps - 1) * dil;
    const float eps = 1e-6f;
    std::vector<DevBuf<uint8_t>*> owned;
    std::vector<const uint8_t*> sw, ss;
    std::vector<float> sgs;
    for (int i = 0; i < n_shards; ++i) {
      std::vector<uint8_t> wq(size_t(rps) * hd / 2), sc(size_t(rps) * hd / 16);
      for (auto& x : wq) x = uint8_t(g.next() & 0xff);
      for (auto& x : sc) x = rand_e4m3_scale(g);
      owned.push_back(new DevBuf<uint8_t>(wq));
      sw.push_back(owned.back()->p);
      owned.push_back(new DevBuf<uint8_t>(sc));
      ss.push_back(owned.back()->p);
      sgs.push_back(float(g.uni(0.01, 0.05)));
    }
    DevBuf<const uint8_t*> dsw(sw), dss(ss);
    DevBuf<float> dsgs(sgs);
    DevBuf<int64_t> dmul(std::vector<int64_t>{1, 1000003, 998244353}), doff(std::vector<int64_t>{0, 300, 900, 1400}),
        dvoc(std::vector<int64_t>{300, 600, 500, 600});
    DevBuf<int32_t> dorder(std::vector<int32_t>{1, 2, 3, 2});
    PleTable tb;
    tb.shard_weight = dsw.p;
    tb.shard_scale = dss.p;
    tb.shard_global_scale = dsgs.p;
    tb.multipliers = dmul.p;
    tb.offsets = doff.p;
    tb.vocab_sizes = dvoc.p;
    tb.head_order = dorder.p;
    tb.heads = heads;
    tb.head_dim = hd;
    tb.max_n = max_n;
    tb.n_shards = n_shards;
    tb.rows_per_shard = rps;
    DevBuf<uint16_t> kp(rand_bf16(g, size_t(w) * emb, -0.1, 0.1)), vp(rand_bf16(g, size_t(D) * emb, -0.1, 0.1));
    Weight wk, wv;
    wk.weight = kp.p;
    wv.weight = vp.p;
    std::vector<int32_t> ng(size_t(B) * max_n);
    for (auto& x : ng) x = int32_t(g.below(200000));
    const std::vector<uint16_t> h = rand_bf16(g, size_t(B) * w, -2, 2);
    const std::vector<float> nk = rand_f32(g, w, 0.5, 1.5), nq = rand_f32(g, w, 0.5, 1.5),
                             nc = rand_f32(g, w, 0.5, 1.5), cwv = rand_f32(g, size_t(w) * taps, -0.5, 0.5);
    DevBuf<int32_t> dng(ng);
    DevBuf<uint16_t> dh(h), hB(size_t(B) * w), hS(size_t(B) * w);
    DevBuf<float> dnk(nk), dnq(nq), dnc(nc), dcw(cwv);
    std::vector<DevBuf<uint16_t>*> tB, tS;
    std::vector<uint16_t*> tp;
    for (int r = 0; r < B; ++r) {
      const auto t0 = rand_bf16(g, size_t(nt) * w, -1, 1);
      tB.push_back(new DevBuf<uint16_t>(t0));
      tS.push_back(new DevBuf<uint16_t>(t0));
      tp.push_back(tB.back()->p);
    }
    DevBuf<uint16_t*> dtp(tp);
    DevBuf<uint8_t> wsB(ple_step_workspace_bytes(B, S, D, emb)), ws1(ple_step_workspace_bytes(1, S, D, emb));
    LAUNCH_OK(launch_ple_step_batched(dng.p, tb, wk, wv, dh.p, dnk.p, dnq.p, dnc.p, dcw.p, dtp.p, hB.p, wsB.p, eps, B, S,
                                      D, taps, dil, nullptr));
    for (int r = 0; r < B; ++r)
      LAUNCH_OK(launch_ple_step(dng.p + size_t(r) * max_n, tb, wk, wv, dh.p + size_t(r) * w, dnk.p, dnq.p, dnc.p, dcw.p,
                                tS[r]->p, hS.p + size_t(r) * w, ws1.p, eps, 1, S, D, taps, dil, nullptr));
    SYNC_OK();
    check_bits("ple_step_batched h_out == 4 x ple_step(rows=1)", hB.get(), hS.get());
    std::vector<uint16_t> a1, a2;
    for (int r = 0; r < B; ++r) {
      const auto x1 = tB[r]->get(), x2 = tS[r]->get();
      a1.insert(a1.end(), x1.begin(), x1.end());
      a2.insert(a2.end(), x2.begin(), x2.end());
    }
    check_bits("ple_step_batched per-slot tails == single-slot", a1, a2);
    for (auto* p : owned) delete p;
    for (int r = 0; r < B; ++r) delete tB[r], delete tS[r];
  }
}

int main() {
  int dev = 0;
  CUDA_OK(cudaGetDevice(&dev));
  cudaDeviceProp prop{};
  CUDA_OK(cudaGetDeviceProperties(&prop, dev));
  std::printf("dflash2_kernels_test on %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);
  if (prop.major < 12) std::printf("  note: kernels target sm_120a / sm_121a; running on an older device\n");

  test_moe_grouped();
  test_gdn_verify_commit();
  test_qsa_verify_devpos();
  test_ple_verify_commit();
  test_accept_and_taps();
  test_df_rmsnorm_conv();
  test_df_qkv();
  test_df_sliding_gqa();
  test_df_silu_topk();
  test_df_selector();
  test_nvfp4_quant();
  test_nvfp4_uploader();
  test_hc_fused();
  test_gdn_prefill();
  test_batched_slots();
  SYNC_OK();

  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  std::fputs(g_failures ? "DFLASH2 / VERIFY KERNELS: FAIL\n" : "DFLASH2 / VERIFY KERNELS: PASS\n", stdout);
  return g_failures ? 1 : 0;
}
