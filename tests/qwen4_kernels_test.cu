// Standalone verification of the Qwen4 Blackwell kernels against CPU FP64 references.
//
//   nvcc -std=c++20 -O2 -arch=sm_121a -Iinclude -Ikernels/cuda \
//        tests/qwen4_kernels_test.cu kernels/cuda/qwen4_gemv.cu kernels/cuda/qwen4_layers.cu \
//        -o qwen4_kernels_test && ./qwen4_kernels_test [--bench]
//
// The run ends with a sustained-bandwidth check (W8A16 lm_head, MXFP8 GDN in_proj_qkv, NVFP4
// MoE top-8): 10 iterations by default, 200 with --bench.  It reports GB/s and never fails.
//
// Each kernel is compared with a double-precision reference that rounds to BF16 at the same
// points as the kernel (tolerance-based, since libm and FMA contraction differ between host and
// device), and every multi-row launch is compared bit-for-bit with the equivalent one-row
// launches (batch invariance).  Exit status is non-zero on any failure.
#include "blackfold/qwen4_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace bf::qwen4;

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
static double h_e4m3(uint32_t c) {
  const uint32_t e = (c >> 3) & 15u, m = c & 7u;
  if (e == 15u && m == 7u) return NAN;
  const double v = e == 0u ? std::ldexp(double(m), -9) : std::ldexp(double(8 + m), int(e) - 10);
  return (c & 128u) ? -v : v;
}
static double h_ue8m0(uint32_t u) { return u == 255u ? 0.0 : std::ldexp(1.0, int(u) - 127); }
static double h_fp4(uint32_t c) {
  static const double t[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
  const double v = t[c & 7u];
  return (c & 8u) ? -v : v;
}
static double sigm(double x) { return 1.0 / (1.0 + std::exp(-x)); }
static double silu(double x) { return x * sigm(x); }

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
  std::vector<T> get() const {
    std::vector<T> v(n);
    CUDA_OK(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
  }
  void copy_from(const DevBuf& o) {
    CUDA_OK(cudaMemcpy(p, o.p, n * sizeof(T), cudaMemcpyDeviceToDevice));
  }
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
  std::printf("    %-44s n=%-8zu max|ref|=%-10.4g max_err=%-10.3g bad=%zu\n", name, got.size(), scale, worst, bad);
  BF_REQUIRE(bad == 0, "%s: %zu/%zu out of tolerance; first at %zu got %.8g ref %.8g", name, bad, got.size(), first,
             double(got[first]), ref[first]);
}

template <class T>
static void check_bits(const char* name, const std::vector<T>& a, const std::vector<T>& b) {
  size_t first = a.size();
  if (a.size() == b.size())
    for (size_t i = 0; i < a.size(); ++i)
      if (std::memcmp(&a[i], &b[i], sizeof(T)) != 0) {
        first = i;
        break;
      }
  const bool same = a.size() == b.size() && first == a.size();
  std::printf("    %-44s bitwise %s\n", name, same ? "identical" : "DIFFERENT");
  BF_REQUIRE(same, "%s: sizes %zu/%zu, first mismatch at %zu", name, a.size(), b.size(), first);
}

template <class T>
static std::vector<T> slice(const std::vector<T>& v, size_t at, size_t n) {
  return std::vector<T>(v.begin() + static_cast<ptrdiff_t>(at), v.begin() + static_cast<ptrdiff_t>(at + n));
}

// =============================================================================================
// GEMV
// =============================================================================================
struct HostWeight {
  WeightFormat fmt;
  int n, k;
  std::vector<uint8_t> w;
  std::vector<uint8_t> s;
  float gs = 1.0f;
  std::vector<float> rs;  // W8A16 row scales
  double at(int row, int col) const {
    const size_t i = size_t(row) * k + col;
    switch (fmt) {
      case WeightFormat::BF16: return h_bf2f(uint16_t(w[2 * i] | (w[2 * i + 1] << 8)));
      case WeightFormat::MXFP8: return h_e4m3(w[i]) * h_ue8m0(s[size_t(row) * (k / 32) + col / 32]);
      case WeightFormat::NVFP4: {
        const uint32_t code = (w[i / 2] >> ((i & 1) * 4)) & 15u;
        return h_fp4(code) * h_e4m3(s[size_t(row) * (k / 16) + col / 16]) * double(gs);
      }
      case WeightFormat::W8A16: return double(static_cast<int8_t>(w[i])) * double(rs[row]);
    }
    return 0.0;
  }
};

static uint8_t rand_e4m3_finite(Rng& g) {
  uint8_t b = uint8_t(g.next() & 0xffu);
  if ((b & 0x7fu) == 0x7fu) b ^= 1u;
  return b;
}
static uint8_t rand_e4m3_scale(Rng& g) { return uint8_t(0x28u + g.below(0x19u)); }  // 0.25 .. 2.0

static HostWeight make_weight(Rng& g, WeightFormat fmt, int n, int k, double bf_range = 0.05) {
  HostWeight hw{fmt, n, k, {}, {}, 1.0f, {}};
  const size_t nk = size_t(n) * k;
  if (fmt == WeightFormat::BF16) {
    hw.w.resize(2 * nk);
    for (size_t i = 0; i < nk; ++i) {
      const uint16_t b = h_f2bf(float(g.uni(-bf_range, bf_range)));
      hw.w[2 * i] = uint8_t(b & 0xff);
      hw.w[2 * i + 1] = uint8_t(b >> 8);
    }
  } else if (fmt == WeightFormat::MXFP8) {
    hw.w.resize(nk);
    for (auto& b : hw.w) b = rand_e4m3_finite(g);
    hw.s.resize(size_t(n) * (k / 32));
    for (auto& b : hw.s) b = uint8_t(118 + g.below(8));
    hw.s[0] = 255;  // NaN scale guard -> zero contribution
    if (hw.s.size() > 1) hw.s[1] = 0;  // 2^-127
  } else if (fmt == WeightFormat::W8A16) {
    hw.w.resize(nk);
    for (auto& b : hw.w) b = uint8_t(int8_t(int(g.below(255)) - 127));  // -127 .. 127
    hw.rs.resize(size_t(n));
    for (auto& r : hw.rs) r = float(g.uni(1e-4, 1e-3));
  } else {
    hw.w.resize(nk / 2);
    for (auto& b : hw.w) b = uint8_t(g.next() & 0xffu);
    hw.s.resize(size_t(n) * (k / 16));
    for (auto& b : hw.s) b = rand_e4m3_scale(g);
    hw.gs = float(g.uni(0.005, 0.02));
  }
  return hw;
}

struct DevWeight {
  DevBuf<uint8_t> w, s;
  DevBuf<float> rs;
  Weight view;
  explicit DevWeight(const HostWeight& h)
      : w(h.w), s(h.s.empty() ? std::vector<uint8_t>(1, 0) : h.s), rs(h.rs.empty() ? std::vector<float>(1, 0.0f) : h.rs) {
    view.format = h.fmt;
    view.weight = w.p;
    view.scale = h.s.empty() ? nullptr : s.p;
    view.global_scale = h.gs;
    view.row_scale = h.rs.empty() ? nullptr : rs.p;
  }
};

static std::vector<double> ref_gemv(const HostWeight& w, const std::vector<uint16_t>& x, int rows) {
  std::vector<double> y(size_t(rows) * w.n);
  for (int r = 0; r < rows; ++r)
    for (int n = 0; n < w.n; ++n) {
      double acc = 0.0;
      if (w.fmt == WeightFormat::NVFP4) {
        for (int k = 0; k < w.k; ++k) acc += double(h_bf2f(x[size_t(r) * w.k + k])) * (w.at(n, k) / double(w.gs));
        acc *= double(w.gs);
      } else {
        for (int k = 0; k < w.k; ++k) acc += double(h_bf2f(x[size_t(r) * w.k + k])) * w.at(n, k);
      }
      y[size_t(r) * w.n + n] = acc;
    }
  return y;
}

static void test_gemv_case(const char* label, WeightFormat fmt, int n, int k, uint64_t seed) {
  std::printf("  gemv %s (N=%d K=%d)\n", label, n, k);
  Rng g(seed);
  const int R = 6;
  HostWeight hw = make_weight(g, fmt, n, k);
  DevWeight dw(hw);
  const std::vector<uint16_t> x = rand_bf16(g, size_t(R) * k, -1.0, 1.0);
  DevBuf<uint16_t> dx(x), y6(size_t(R) * n), y3(size_t(3) * n), y1(static_cast<size_t>(n));
  DevBuf<float> f6(size_t(R) * n), f1(static_cast<size_t>(n));

  LAUNCH_OK(launch_gemv(dw.view, dx.p, y6.p, f6.p, R, n, k, nullptr));
  LAUNCH_OK(launch_gemv(dw.view, dx.p, y3.p, nullptr, 3, n, k, nullptr));
  SYNC_OK();
  const std::vector<double> ref = ref_gemv(hw, x, R);
  const std::vector<uint16_t> out6 = y6.get(), out3 = y3.get();
  const std::vector<float> outf6 = f6.get();
  check_close("fp32 sum vs fp64", outf6, ref, 2e-5, 2e-5);
  check_close("bf16 out vs fp64", to_f(out6), ref, 1e-3, 8e-3);
  check_bits("rows=3 == rows=6 prefix", out3, slice(out6, 0, size_t(3) * n));
  for (int r = 0; r < R; ++r) {
    LAUNCH_OK(launch_gemv(dw.view, dx.p + size_t(r) * k, y1.p, f1.p, 1, n, k, nullptr));
    SYNC_OK();
    char nm[64];
    std::snprintf(nm, sizeof nm, "M=1 row %d == M=6 row %d (bf16)", r, r);
    check_bits(nm, y1.get(), slice(out6, size_t(r) * n, n));
    std::snprintf(nm, sizeof nm, "M=1 row %d == M=6 row %d (fp32)", r, r);
    check_bits(nm, f1.get(), slice(outf6, size_t(r) * n, n));
  }
  // Programmatic dependent launch must not change a bit.
  const bool pdl = pdl_enabled();
  set_pdl_enabled(!pdl);
  DevBuf<uint16_t> yp(size_t(R) * n);
  DevBuf<float> fp(size_t(R) * n);
  const int rc = launch_gemv(dw.view, dx.p, yp.p, fp.p, R, n, k, nullptr);
  set_pdl_enabled(pdl);
  LAUNCH_OK(rc);
  SYNC_OK();
  check_bits(pdl ? "rows=6 PDL off == PDL on (fp32)" : "rows=6 PDL on == PDL off (fp32)", fp.get(), outf6);
}

// Two dependent GEMVs (y1 = W1 x, y2 = W2 y1) captured into a CUDA Graph with PDL, replayed, and
// compared bit for bit with eager launches.
static void test_gemv_graph_pdl() {
  std::printf("  gemv chain in a CUDA Graph (PDL %s)\n", pdl_enabled() ? "on" : "off");
  Rng g(17);
  const int K = 2048, N1 = 1024, N2 = 777;
  const HostWeight h1 = make_weight(g, WeightFormat::NVFP4, N1, K), h2 = make_weight(g, WeightFormat::W8A16, N2, N1);
  DevWeight w1(h1), w2(h2);
  DevBuf<uint16_t> dx(rand_bf16(g, K, -1, 1)), y1(N1), y2(N2), g1(N1), g2(N2);
  LAUNCH_OK(launch_gemv(w1.view, dx.p, y1.p, nullptr, 1, N1, K, nullptr));
  LAUNCH_OK(launch_gemv(w2.view, y1.p, y2.p, nullptr, 1, N2, N1, nullptr));
  SYNC_OK();
  cudaStream_t st;
  CUDA_OK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  cudaGraph_t graph;
  cudaGraphExec_t exec;
  CUDA_OK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
  const int e1 = launch_gemv(w1.view, dx.p, g1.p, nullptr, 1, N1, K, st);
  const int e2 = launch_gemv(w2.view, g1.p, g2.p, nullptr, 1, N2, N1, st);
  CUDA_OK(cudaStreamEndCapture(st, &graph));
  BF_REQUIRE(e1 == 0 && e2 == 0, "capture launches returned %d / %d", e1, e2);
  CUDA_OK(cudaGraphInstantiate(&exec, graph, 0));
  for (int i = 0; i < 3; ++i) CUDA_OK(cudaGraphLaunch(exec, st));
  CUDA_OK(cudaStreamSynchronize(st));
  check_bits("graph y1 == eager y1", g1.get(), y1.get());
  check_bits("graph y2 (depends on y1) == eager y2", g2.get(), y2.get());
  CUDA_OK(cudaGraphExecDestroy(exec));
  CUDA_OK(cudaGraphDestroy(graph));
  CUDA_OK(cudaStreamDestroy(st));
}

// launch_quantize_w8a16 against a host emulation (exact), then W8A16 GEMV vs the BF16 GEMV.
static void test_quantize_w8a16() {
  std::printf("  quantize bf16 -> w8a16\n");
  Rng g(19);
  const int N = 45, K = 777;
  std::vector<uint16_t> w = rand_bf16(g, size_t(N) * K, -0.08, 0.08);
  for (int k = 0; k < K; ++k) w[size_t(3) * K + k] = 0;  // all-zero row -> scale 1
  w[size_t(5) * K + 9] = h_f2bf(-0.09f);                  // negative max magnitude
  DevBuf<uint16_t> dw(w);
  DevBuf<int8_t> dq(size_t(N) * K);
  DevBuf<float> drs(static_cast<size_t>(N));
  LAUNCH_OK(launch_quantize_w8a16(dw.p, dq.p, drs.p, N, K, nullptr));
  SYNC_OK();
  std::vector<int8_t> rq(size_t(N) * K);
  std::vector<float> rrs(N);
  for (int n = 0; n < N; ++n) {
    float amax = 0.0f;
    for (int k = 0; k < K; ++k) amax = std::max(amax, std::fabs(h_bf2f(w[size_t(n) * K + k])));
    const float sc = amax > 0.0f ? amax / 127.0f : 1.0f;
    rrs[n] = sc;
    for (int k = 0; k < K; ++k) {
      const float v = std::rint(h_bf2f(w[size_t(n) * K + k]) / sc);
      rq[size_t(n) * K + k] = static_cast<int8_t>(static_cast<int>(std::min(std::max(v, -127.0f), 127.0f)));
    }
  }
  check_bits("w8a16 row scales", drs.get(), rrs);
  check_bits("w8a16 int8 codes", dq.get(), rq);
  Weight q;
  q.format = WeightFormat::W8A16;
  q.weight = dq.p;
  q.row_scale = drs.p;
  DevBuf<uint16_t> dx(rand_bf16(g, size_t(2) * K, -1, 1)), yq(size_t(2) * N), yb(size_t(2) * N);
  LAUNCH_OK(launch_gemv(q, dx.p, yq.p, nullptr, 2, N, K, nullptr));
  LAUNCH_OK(launch_gemv_bf16(dx.p, dw.p, yb.p, nullptr, 2, N, K, nullptr));
  SYNC_OK();
  const std::vector<float> fb = to_f(yb.get());
  check_close("w8a16(quantized) gemv vs bf16 gemv", to_f(yq.get()), std::vector<double>(fb.begin(), fb.end()), 3e-2,
              2e-2);
}

static void test_gemv() {
  std::printf("[gemv]\n");
  test_gemv_case("bf16", WeightFormat::BF16, 131, 2048, 11);
  test_gemv_case("bf16 odd-K", WeightFormat::BF16, 37, 1003, 12);
  test_gemv_case("mxfp8", WeightFormat::MXFP8, 131, 2048, 13);
  test_gemv_case("nvfp4", WeightFormat::NVFP4, 131, 2048, 14);
  test_gemv_case("nvfp4 K=512", WeightFormat::NVFP4, 64, 512, 15);
  test_gemv_case("nvfp4 K=1040 (half chunk)", WeightFormat::NVFP4, 67, 1040, 16);
  test_gemv_case("mxfp8 K=8192 (M>1 reads x from global)", WeightFormat::MXFP8, 67, 8192, 17);
  test_gemv_case("w8a16", WeightFormat::W8A16, 131, 2048, 18);
  test_gemv_case("w8a16 odd-K", WeightFormat::W8A16, 37, 1003, 19);
  test_quantize_w8a16();
  test_gemv_graph_pdl();
  // Argument validation.
  BF_REQUIRE(launch_gemv_mxfp8(nullptr, nullptr, nullptr, nullptr, nullptr, 1, 1, 33, nullptr) != 0,
             "mxfp8 must reject K %% 32 != 0");
  BF_REQUIRE(launch_gemv_w8a16(nullptr, nullptr, nullptr, nullptr, nullptr, 1, 1, 16, nullptr) != 0,
             "w8a16 must reject a null row scale");
}

// =============================================================================================
// Embedding + HC
// =============================================================================================
static void test_embed() {
  std::printf("[embed]\n");
  Rng g(21);
  const int vocab = 1000, hidden = 256, streams = 4, rows = 3;
  const std::vector<uint16_t> table = rand_bf16(g, size_t(vocab) * hidden, -1, 1);
  const std::vector<int32_t> tok = {5, 999, 1000};
  DevBuf<uint16_t> dt(table), out(size_t(rows) * streams * hidden);
  DevBuf<int32_t> dtok(tok);
  LAUNCH_OK(launch_embed_lookup(dtok.p, dt.p, out.p, rows, hidden, streams, vocab, nullptr));
  SYNC_OK();
  std::vector<uint16_t> ref(size_t(rows) * streams * hidden, 0);
  for (int r = 0; r < rows; ++r)
    for (int s = 0; s < streams; ++s)
      for (int d = 0; d < hidden; ++d)
        ref[(size_t(r) * streams + s) * hidden + d] =
            tok[r] < vocab ? table[size_t(tok[r]) * hidden + d] : uint16_t(0);
  check_bits("embed replicate x4 (+ OOB -> 0)", out.get(), ref);
}

static void test_hc() {
  std::printf("[hc]\n");
  Rng g(31);
  const int rows = 3, hidden = 2048, streams = 4, wide = hidden * streams;
  // RMSNorm (flattened HC state), centred and classic weights.
  for (int centered = 0; centered < 2; ++centered) {
    const std::vector<uint16_t> x = rand_bf16(g, size_t(rows) * wide, -3, 3);
    const std::vector<uint16_t> w = centered ? rand_bf16(g, wide, -0.5, 0.5) : rand_bf16(g, wide, 0.5, 1.5);
    DevBuf<uint16_t> dx(x), dw(w), dy(x.size());
    LAUNCH_OK(launch_hc_norm(dx.p, dw.p, dy.p, rows, wide, 1e-6f, centered, nullptr));
    SYNC_OK();
    std::vector<double> ref(x.size());
    for (int r = 0; r < rows; ++r) {
      double ss = 0;
      for (int d = 0; d < wide; ++d) ss += std::pow(h_bf2f(x[size_t(r) * wide + d]), 2);
      const double rinv = 1.0 / std::sqrt(ss / wide + 1e-6);
      for (int d = 0; d < wide; ++d) {
        const double n = h_bf2f(x[size_t(r) * wide + d]) * rinv;
        ref[size_t(r) * wide + d] = centered ? n * (1.0 + h_bf2f(w[d])) : rb(n) * h_bf2f(w[d]);
      }
    }
    check_close(centered ? "hc_norm centered (1+w)" : "hc_norm classic w", to_f(dy.get()), ref, 1e-3, 8e-3);
  }
  // Activation.
  for (int inj = 0; inj < 2; ++inj) {
    const long long count = 4096;
    const std::vector<uint16_t> x = rand_bf16(g, count, -8, 8);
    DevBuf<uint16_t> dx(x), dy(count);
    LAUNCH_OK(launch_hc_act(dx.p, dy.p, count, streams, inj, nullptr));
    SYNC_OK();
    std::vector<double> ref(count);
    for (long long i = 0; i < count; ++i) {
      const double d = rb(h_bf2f(x[i]) / streams);
      ref[i] = inj ? 2.0 * rb(sigm(d)) : silu(d);
    }
    check_close(inj ? "hc_act injection 2*sigmoid" : "hc_act silu", to_f(dy.get()), ref, 1e-3, 8e-3);
  }
  // Pre-mix.
  {
    const std::vector<uint16_t> h = rand_bf16(g, size_t(rows) * wide, -2, 2);
    const std::vector<uint16_t> c = rand_bf16(g, size_t(rows) * streams, -1, 1);
    DevBuf<uint16_t> dh(h), dc(c), dout(size_t(rows) * hidden);
    LAUNCH_OK(launch_hc_mix(dh.p, dc.p, dout.p, rows, hidden, streams, nullptr));
    SYNC_OK();
    std::vector<double> ref(size_t(rows) * hidden);
    for (int r = 0; r < rows; ++r)
      for (int d = 0; d < hidden; ++d) {
        double acc = 0;
        for (int s = 0; s < streams; ++s)
          acc += double(h_bf2f(c[r * streams + s])) * h_bf2f(h[(size_t(r) * streams + s) * hidden + d]);
        ref[size_t(r) * hidden + d] = acc;
      }
    check_close("hc_mix", to_f(dout.get()), ref, 1e-3, 8e-3);
  }
  // Write-back, both rounding modes, out of place and in place.
  for (int rm = 0; rm < 2; ++rm) {
    const std::vector<uint16_t> h = rand_bf16(g, size_t(rows) * wide, -2, 2);
    const std::vector<uint16_t> br = rand_bf16(g, size_t(rows) * hidden, -2, 2);
    const std::vector<uint16_t> inj = rand_bf16(g, size_t(rows) * streams, 0, 2);
    DevBuf<uint16_t> dh(h), dbr(br), dinj(inj), dout(h.size()), dinplace(h);
    LAUNCH_OK(launch_hc_writeback(dh.p, dbr.p, dinj.p, dout.p, rows, hidden, streams, rm, nullptr));
    LAUNCH_OK(launch_hc_writeback(dinplace.p, dbr.p, dinj.p, dinplace.p, rows, hidden, streams, rm, nullptr));
    SYNC_OK();
    std::vector<double> ref(h.size());
    for (int r = 0; r < rows; ++r)
      for (int s = 0; s < streams; ++s)
        for (int d = 0; d < hidden; ++d) {
          const size_t i = (size_t(r) * streams + s) * hidden + d;
          const double prod = double(h_bf2f(br[size_t(r) * hidden + d])) * h_bf2f(inj[r * streams + s]);
          ref[i] = h_bf2f(h[i]) + (rm ? rb(prod) : prod);
        }
    const std::vector<uint16_t> out = dout.get();
    check_close(rm ? "hc_writeback round_mid" : "hc_writeback fma", to_f(out), ref, 1e-3, 8e-3);
    check_bits("hc_writeback in-place == out-of-place", dinplace.get(), out);
  }
}

// =============================================================================================
// GDN
// =============================================================================================
struct GdnHost {
  int NK, NV, C, rows;
  std::vector<uint16_t> qkv, z, b, a, tail, conv_w, norm_w;
  std::vector<float> a_log, dt_bias, state;
};

// Mirrors gdn_step_kernel's rounding points in double; advances state and returns out.
static std::vector<double> ref_gdn(const GdnHost& p, std::vector<double>& S, float eps) {
  const int DK = 128, DV = 128, T = 4, C = p.C, NK = p.NK, NV = p.NV;
  std::vector<double> out(size_t(p.rows) * NV * DV);
  std::vector<double> act(C);
  for (int r = 0; r < p.rows; ++r) {
    for (int c = 0; c < C; ++c) {
      double acc = 0;
      for (int tap = 0; tap < T; ++tap) {
        const int at = r + tap;
        const double x = at < T - 1 ? h_bf2f(p.tail[size_t(at) * C + c]) : h_bf2f(p.qkv[size_t(at - (T - 1)) * C + c]);
        acc += double(h_bf2f(p.conv_w[size_t(c) * T + tap])) * x;
      }
      act[c] = rb(silu(acc));
    }
    for (int hv = 0; hv < NV; ++hv) {
      const int hk = hv / (NV / NK);
      double q[128], k[128], v[128];
      double qs = 0, ks = 0;
      for (int i = 0; i < DK; ++i) {
        q[i] = act[hk * DK + i];
        k[i] = act[NK * DK + hk * DK + i];
        qs += q[i] * q[i];
        ks += k[i] * k[i];
      }
      for (int i = 0; i < DV; ++i) v[i] = act[2 * NK * DK + hv * DV + i];
      const double qi = 1.0 / std::sqrt(qs + 1e-6) / std::sqrt(double(DK)), ki = 1.0 / std::sqrt(ks + 1e-6);
      for (int i = 0; i < DK; ++i) {
        q[i] *= qi;
        k[i] *= ki;
      }
      const double av = h_bf2f(p.a[size_t(r) * NV + hv]), bv = h_bf2f(p.b[size_t(r) * NV + hv]);
      const double x = av + p.dt_bias[hv];
      const double sp = x > 20 ? x : std::log1p(std::exp(x));
      const double gdec = std::exp(-std::exp(double(p.a_log[hv])) * sp);
      const double beta = rb(sigm(bv));
      double y[128], ss = 0;
      for (int j = 0; j < DV; ++j) {
        double* s = &S[(size_t(hv) * DV + j) * DK];
        double kv = 0;
        for (int i = 0; i < DK; ++i) {
          s[i] *= gdec;
          kv += s[i] * k[i];
        }
        const double delta = (v[j] - kv) * beta;
        double o = 0;
        for (int i = 0; i < DK; ++i) {
          s[i] += k[i] * delta;
          o += s[i] * q[i];
        }
        y[j] = rb(o);
        ss += y[j] * y[j];
      }
      const double rinv = 1.0 / std::sqrt(ss / DV + eps);
      for (int j = 0; j < DV; ++j) {
        const double yn = rb(rb(y[j] * rinv) * h_bf2f(p.norm_w[j]));
        const double zv = h_bf2f(p.z[size_t(r) * NV * DV + hv * DV + j]);
        out[size_t(r) * NV * DV + hv * DV + j] = rb(yn * sigm(zv));
      }
    }
  }
  return out;
}

static void test_gdn() {
  std::printf("[gdn]\n");
  Rng g(41);
  GdnHost p;
  p.NK = 16;
  p.NV = 32;
  p.C = 2 * p.NK * 128 + p.NV * 128;
  p.rows = 3;
  const int NVD = p.NV * 128;
  const float eps = 1e-6f;
  p.qkv = rand_bf16(g, size_t(p.rows) * p.C, -1, 1);
  p.z = rand_bf16(g, size_t(p.rows) * NVD, -2, 2);
  p.b = rand_bf16(g, size_t(p.rows) * p.NV, -2, 2);
  p.a = rand_bf16(g, size_t(p.rows) * p.NV, -2, 2);
  p.tail = rand_bf16(g, size_t(3) * p.C, -1, 1);
  p.conv_w = rand_bf16(g, size_t(p.C) * 4, -0.5, 0.5);
  p.norm_w = rand_bf16(g, 128, 0.5, 1.5);
  p.a_log = rand_f32(g, p.NV, -1.0, 0.5);
  p.dt_bias = rand_f32(g, p.NV, -1.0, 1.0);
  p.state = rand_f32(g, size_t(p.NV) * 128 * 128, -0.1, 0.1);

  DevBuf<uint16_t> qkv(p.qkv), z(p.z), b(p.b), a(p.a), cw(p.conv_w), nw(p.norm_w);
  DevBuf<float> alog(p.a_log), dtb(p.dt_bias);
  const size_t SN = p.state.size();
  // Multi-row launch.
  DevBuf<uint16_t> tailA(p.tail), outA(size_t(p.rows) * NVD);
  DevBuf<float> stA(p.state), hist(size_t(p.rows) * SN);
  LAUNCH_OK(launch_gdn_step(qkv.p, z.p, b.p, a.p, tailA.p, cw.p, alog.p, dtb.p, nw.p, eps, stA.p, hist.p, outA.p,
                            p.rows, p.NK, p.NV, 1, 0, nullptr));
  SYNC_OK();
  std::vector<double> S(p.state.begin(), p.state.end());
  const std::vector<double> ref = ref_gdn(p, S, eps);
  const std::vector<uint16_t> outv = outA.get();
  const std::vector<float> stv = stA.get(), histv = hist.get();
  check_close("gdn out (rows=3) vs fp64", to_f(outv), ref, 1e-2, 2e-2);
  check_close("gdn fp32 state vs fp64", stv, S, 5e-3, 2e-2);
  check_bits("gdn conv tail == last 3 inputs", tailA.get(), slice(p.qkv, 0, size_t(3) * p.C));
  check_bits("gdn state_hist[last] == state", slice(histv, 2 * SN, SN), stv);

  // Three one-row launches must reproduce the three-row launch bit for bit.
  DevBuf<uint16_t> tailB(p.tail), outB(size_t(p.rows) * NVD);
  DevBuf<float> stB(p.state);
  std::vector<float> st_after0;
  for (int r = 0; r < p.rows; ++r) {
    LAUNCH_OK(launch_gdn_step(qkv.p + size_t(r) * p.C, z.p + size_t(r) * NVD, b.p + size_t(r) * p.NV,
                              a.p + size_t(r) * p.NV, tailB.p, cw.p, alog.p, dtb.p, nw.p, eps, stB.p, nullptr,
                              outB.p + size_t(r) * NVD, 1, p.NK, p.NV, 1, 0, nullptr));
    SYNC_OK();
    if (r == 0) st_after0 = stB.get();
  }
  check_bits("gdn out rows=3 == 3 x rows=1", outB.get(), outv);
  check_bits("gdn state rows=3 == 3 x rows=1", stB.get(), stv);
  check_bits("gdn tail rows=3 == 3 x rows=1", tailB.get(), tailA.get());
  check_bits("gdn state_hist[0] == state after row 0", slice(histv, 0, SN), st_after0);
}

// =============================================================================================
// QSA
// =============================================================================================
struct QsaHostRef {
  QsaConfig c;
  int max_ctx;
  std::vector<double> kc, vc, ikc;  // [KV, max_ctx, D], [KV, max_ctx, D], [max_ctx, ID]

  QsaHostRef(const QsaConfig& cfg, int ctx) : c(cfg), max_ctx(ctx) {
    kc.assign(size_t(c.kv_heads) * ctx * c.head_dim, 0.0);
    vc = kc;
    ikc.assign(size_t(ctx) * c.index_head_dim, 0.0);
  }

  std::vector<double> norm(const uint16_t* x, const uint16_t* w, int width) const {
    double ss = 0;
    for (int d = 0; d < width; ++d) ss += std::pow(h_bf2f(x[d]), 2);
    const double rinv = 1.0 / std::sqrt(ss / width + c.eps);
    std::vector<double> y(width);
    for (int d = 0; d < width; ++d) y[d] = rb(h_bf2f(x[d]) * rinv * (1.0 + h_bf2f(w[d])));
    return y;
  }
  void rope(std::vector<double>& y, int pos) const {
    const int half = c.rotary_dim / 2;
    std::vector<double> o = y;
    for (int d = 0; d < c.rotary_dim; ++d) {
      const int i = d < half ? d : d - half;
      const double inv = 1.0 / std::pow(double(c.rope_theta), double(2 * i) / c.rotary_dim);
      const double ang = double(float(pos)) * inv;
      const double cs = rb(std::cos(ang)), sn = rb(std::sin(ang));
      const double partner = d < half ? -y[d + half] : y[d - half];
      o[d] = rb(rb(y[d] * cs) + rb(partner * sn));
    }
    y = o;
  }

  // One token; returns the gated output [H, D].  sel/cnt: the kernel's attended list for sparse rows.
  std::vector<double> step(int pos, const uint16_t* qg, const uint16_t* kn, const uint16_t* vn, const uint16_t* iqk,
                           const std::vector<uint16_t>& qw, const std::vector<uint16_t>& kw,
                           const std::vector<uint16_t>& iqw, const std::vector<uint16_t>& ikw, const int32_t* sel,
                           int cnt, const char* tag) {
    const int H = c.heads, KV = c.kv_heads, D = c.head_dim, IH = c.index_heads, ID = c.index_head_dim;
    for (int h = 0; h < KV; ++h) {
      std::vector<double> k = norm(kn + size_t(h) * D, kw.data(), D);
      rope(k, pos);
      for (int d = 0; d < D; ++d) {
        kc[(size_t(h) * max_ctx + pos) * D + d] = k[d];
        vc[(size_t(h) * max_ctx + pos) * D + d] = h_bf2f(vn[size_t(h) * D + d]);
      }
    }
    std::vector<std::vector<double>> iq(IH);
    for (int h = 0; h < IH; ++h) iq[h] = norm(iqk + size_t(h) * ID, iqw.data(), ID);
    {
      std::vector<double> ik = norm(iqk + size_t(IH) * ID, ikw.data(), ID);
      for (int d = 0; d < ID; ++d) ikc[size_t(pos) * ID + d] = ik[d];
    }
    const bool dense = c.budget <= 0 || pos + 1 <= c.budget;
    std::vector<int> toks;
    if (dense) {
      BF_REQUIRE(cnt == pos + 1, "%s pos %d: dense count %d", tag, pos, cnt);
      for (int t = 0; t <= pos; ++t) toks.push_back(t);
    } else {
      const int C = c.compress_ratio, nb = pos / C + 1, K = c.budget / C;
      BF_REQUIRE(cnt == (K - 1) * C + pos % C + 1, "%s pos %d: sparse count %d", tag, pos, cnt);
      std::vector<double> score(nb, 0.0);
      for (int b = 0; b < nb; ++b) {
        const int t0 = b * C, t1 = std::min(b * C + C - 1, pos);
        std::vector<double> kcm(ID, 0.0);
        for (int t = t0; t <= t1; ++t)
          for (int d = 0; d < ID; ++d) kcm[d] += ikc[size_t(t) * ID + d] / double(t1 - t0 + 1);
        for (int h = 0; h < IH; ++h) {
          double dot = 0;
          for (int d = 0; d < ID; ++d) dot += iq[h][d] * kcm[d];
          score[b] += std::max(dot, 0.0);
        }
      }
      std::vector<char> chosen(nb, 0);
      bool ordered = true, in_range = true;
      for (int j = 0; j < cnt; ++j) {
        if (j > 0 && sel[j] <= sel[j - 1]) ordered = false;
        if (sel[j] < 0 || sel[j] > pos) in_range = false;
        else chosen[sel[j] / C] = 1;
      }
      BF_REQUIRE(ordered && in_range, "%s pos %d: selection not ascending / in range", tag, pos);
      BF_REQUIRE(chosen[nb - 1], "%s pos %d: current block not selected", tag, pos);
      int nchosen = 0;
      double min_sel = INFINITY, max_unsel = -INFINITY;
      for (int b = 0; b < nb; ++b) {
        nchosen += chosen[b];
        if (b == nb - 1) continue;
        if (chosen[b]) min_sel = std::min(min_sel, score[b]);
        else max_unsel = std::max(max_unsel, score[b]);
      }
      BF_REQUIRE(nchosen == K, "%s pos %d: %d blocks chosen, want %d", tag, pos, nchosen, K);
      BF_REQUIRE(min_sel >= max_unsel - 5e-3 * (1.0 + std::fabs(max_unsel)),
                 "%s pos %d: selected min score %.6g < unselected max %.6g", tag, pos, min_sel, max_unsel);
      for (int j = 0; j < cnt; ++j) toks.push_back(sel[j]);
    }
    std::vector<double> out(size_t(H) * D);
    const double scale = 1.0 / std::sqrt(double(D));
    for (int h = 0; h < H; ++h) {
      std::vector<double> q = norm(qg + size_t(h) * 2 * D, qw.data(), D);
      rope(q, pos);
      const int kvh = h / (H / KV);
      std::vector<double> s(toks.size());
      double m = -INFINITY;
      for (size_t j = 0; j < toks.size(); ++j) {
        double dot = 0;
        for (int d = 0; d < D; ++d) dot += q[d] * kc[(size_t(kvh) * max_ctx + toks[j]) * D + d];
        s[j] = dot * scale;
        m = std::max(m, s[j]);
      }
      double sum = 0;
      for (double& v : s) sum += (v = std::exp(v - m));
      for (int d = 0; d < D; ++d) {
        double o = 0;
        for (size_t j = 0; j < toks.size(); ++j) o += s[j] * vc[(size_t(kvh) * max_ctx + toks[j]) * D + d];
        const double gate = h_bf2f(qg[size_t(h) * 2 * D + D + d]);
        out[size_t(h) * D + d] = rb(rb(o / sum) * rb(sigm(gate)));
      }
    }
    return out;
  }
};

struct QsaDev {
  DevBuf<uint16_t> kc, vc, ikc;
  QsaDev(const QsaConfig& c, int max_ctx)
      : kc(size_t(c.kv_heads) * max_ctx * c.head_dim),
        vc(size_t(c.kv_heads) * max_ctx * c.head_dim),
        ikc(size_t(max_ctx) * c.index_head_dim) {}
  void copy_from(const QsaDev& o) {
    kc.copy_from(o.kc);
    vc.copy_from(o.vc);
    ikc.copy_from(o.ikc);
  }
};

static void test_qsa() {
  std::printf("[qsa]\n");
  QsaConfig c;  // production head geometry, small budget to exercise the indexer
  c.budget = 16;
  c.compress_ratio = 4;
  const int max_ctx = 48, steps = 40;
  const int H = c.heads, KV = c.kv_heads, D = c.head_dim, IH = c.index_heads, ID = c.index_head_dim;
  const size_t QG = size_t(H) * 2 * D, KN = size_t(KV) * D, IQK = size_t(IH + 1) * ID, OUT = size_t(H) * D;
  Rng g(51);
  const std::vector<uint16_t> qg = rand_bf16(g, max_ctx * QG, -3, 3);
  const std::vector<uint16_t> kn = rand_bf16(g, max_ctx * KN, -2, 2);
  const std::vector<uint16_t> vn = rand_bf16(g, max_ctx * KN, -2, 2);
  const std::vector<uint16_t> iqk = rand_bf16(g, max_ctx * IQK, -2, 2);
  const std::vector<uint16_t> qw = rand_bf16(g, D, -0.3, 0.3), kw = rand_bf16(g, D, -0.3, 0.3);
  const std::vector<uint16_t> iqw = rand_bf16(g, ID, -0.3, 0.3), ikw = rand_bf16(g, ID, -0.3, 0.3);
  DevBuf<uint16_t> dqg(qg), dkn(kn), dvn(vn), diqk(iqk), dqw(qw), dkw(kw), diqw(iqw), dikw(ikw);
  DevBuf<uint8_t> ws(qsa_workspace_bytes(3, max_ctx, c));
  DevBuf<uint16_t> out(3 * OUT);
  DevBuf<int32_t> sel(size_t(3) * c.budget), cnt(3);

  auto run = [&](QsaDev& cache, int pos0, int rows, uint16_t* o, int32_t* s, int32_t* n) {
    return launch_qsa_step(dqg.p + pos0 * QG, dkn.p + pos0 * KN, dvn.p + pos0 * KN, diqk.p + pos0 * IQK, dqw.p, dkw.p,
                           diqw.p, dikw.p, cache.kc.p, cache.vc.p, cache.ikc.p, o, s, n, ws.p, rows, pos0, max_ctx, c,
                           nullptr);
  };

  QsaDev A(c, max_ctx);
  QsaHostRef ref(c, max_ctx);
  std::vector<float> got_all;
  std::vector<double> ref_all;
  for (int pos = 0; pos < steps; ++pos) {
    LAUNCH_OK(run(A, pos, 1, out.p, sel.p, cnt.p));
    SYNC_OK();
    const std::vector<uint16_t> o = out.get();
    const std::vector<int32_t> sv = sel.get(), cv = cnt.get();
    const std::vector<double> r = ref.step(pos, qg.data() + pos * QG, kn.data() + pos * KN, vn.data() + pos * KN,
                                           iqk.data() + pos * IQK, qw, kw, iqw, ikw, sv.data(), cv[0], "seq");
    for (size_t i = 0; i < OUT; ++i) got_all.push_back(h_bf2f(o[i]));
    ref_all.insert(ref_all.end(), r.begin(), r.end());
  }
  check_close("qsa out, 40 decode steps (dense+sparse)", got_all, ref_all, 1e-2, 3e-2);
  {
    std::vector<float> kgot;
    std::vector<double> kref;
    const std::vector<uint16_t> kcv = A.kc.get();
    for (int h = 0; h < KV; ++h)
      for (int p = 0; p < steps; ++p)
        for (int d = 0; d < D; ++d) {
          kgot.push_back(h_bf2f(kcv[(size_t(h) * max_ctx + p) * D + d]));
          kref.push_back(ref.kc[(size_t(h) * max_ctx + p) * D + d]);
        }
    check_close("qsa k cache (norm + partial rope)", kgot, kref, 1e-2, 2e-2);
  }

  // Verify windows: rows=3 must equal three one-row steps, dense (pos 5) and sparse (pos 40).
  for (int pos0 : {5, 40}) {
    QsaDev X(c, max_ctx), Y(c, max_ctx);
    X.copy_from(A);
    Y.copy_from(A);
    DevBuf<uint16_t> o3(3 * OUT), o1(3 * OUT);
    DevBuf<int32_t> s3(size_t(3) * c.budget), n3(3), s1(size_t(3) * c.budget), n1(3);
    LAUNCH_OK(run(X, pos0, 3, o3.p, s3.p, n3.p));
    for (int r = 0; r < 3; ++r)
      LAUNCH_OK(run(Y, pos0 + r, 1, o1.p + r * OUT, s1.p + size_t(r) * c.budget, n1.p + r));
    SYNC_OK();
    char nm[96];
    std::snprintf(nm, sizeof nm, "qsa pos0=%d out rows=3 == 3 x rows=1", pos0);
    check_bits(nm, o3.get(), o1.get());
    std::snprintf(nm, sizeof nm, "qsa pos0=%d counts rows=3 == 3 x rows=1", pos0);
    check_bits(nm, n3.get(), n1.get());
    if (pos0 + 1 > c.budget) {
      std::snprintf(nm, sizeof nm, "qsa pos0=%d selection rows=3 == 3 x rows=1", pos0);
      check_bits(nm, s3.get(), s1.get());
    }
    std::snprintf(nm, sizeof nm, "qsa pos0=%d k/v/idx caches identical", pos0);
    std::vector<uint16_t> ca = X.kc.get(), cb = Y.kc.get();
    const std::vector<uint16_t> va = X.vc.get(), vb = Y.vc.get(), ia = X.ikc.get(), ib = Y.ikc.get();
    ca.insert(ca.end(), va.begin(), va.end());
    ca.insert(ca.end(), ia.begin(), ia.end());
    cb.insert(cb.end(), vb.begin(), vb.end());
    cb.insert(cb.end(), ib.begin(), ib.end());
    check_bits(nm, ca, cb);
  }
}

// Device-position decode state: PLE n-gram prep, position / token helpers.
static void test_decode_state() {
  std::printf("[decode state]\n");
  const int32_t eos = 248044;
  const std::vector<int32_t> toks = {5, 17, eos, 7, 8, eos, eos, 9, 10, 11};
  DevBuf<int32_t> dtok(1), dhist(std::vector<int32_t>{eos, eos}), dng(3), dpos(std::vector<int32_t>{3}), dcopy(1);
  std::vector<int32_t> got, ref;
  int32_t hist[2] = {eos, eos};
  for (const int32_t tok : toks) {
    CUDA_OK(cudaMemcpy(dtok.p, &tok, sizeof tok, cudaMemcpyHostToDevice));
    LAUNCH_OK(launch_ple_decode_prep(dtok.p, dhist.p, dng.p, eos, nullptr));
    SYNC_OK();
    const std::vector<int32_t> ng = dng.get();
    got.insert(got.end(), ng.begin(), ng.end());
    // Host rule (qwen4_engine forward_chunk / ngram_geometry.zig).
    ref.push_back(tok);
    bool cut = false;
    for (int j = 1; j < 3; ++j) {
      const int32_t old = hist[2 - j];
      ref.push_back(cut ? eos : old);
      cut = cut || old == eos;
    }
    hist[0] = hist[1];
    hist[1] = tok;
  }
  check_bits("ple_decode_prep n-grams (eos cut rule)", got, ref);
  check_bits("ple_decode_prep history", dhist.get(), std::vector<int32_t>{hist[0], hist[1]});
  LAUNCH_OK(launch_advance_pos(dpos.p, 1, nullptr));
  LAUNCH_OK(launch_advance_pos(dpos.p, 1, nullptr));
  LAUNCH_OK(launch_advance_pos(dpos.p, -2, nullptr));
  LAUNCH_OK(launch_advance_pos(dpos.p, 5, nullptr));
  LAUNCH_OK(launch_copy_token(dpos.p, dcopy.p, nullptr));
  SYNC_OK();
  check_bits("advance_pos 3 +1 +1 -2 +5 == 8", dpos.get(), std::vector<int32_t>{8});
  check_bits("copy_token", dcopy.get(), std::vector<int32_t>{8});
}

// launch_qsa_decode_devpos + launch_advance_pos captured once into a CUDA Graph and replayed for
// every token must reproduce the host-position path bit for bit (dense and sparse steps).
static void test_qsa_devpos() {
  std::printf("[qsa device-position graph decode]\n");
  QsaConfig c;
  c.budget = 16;
  c.compress_ratio = 4;
  const int max_ctx = 48, steps = 44;
  const int H = c.heads, KV = c.kv_heads, D = c.head_dim, IH = c.index_heads, ID = c.index_head_dim;
  const size_t QG = size_t(H) * 2 * D, KN = size_t(KV) * D, IQK = size_t(IH + 1) * ID, OUT = size_t(H) * D;
  Rng g(52);
  const std::vector<uint16_t> qg = rand_bf16(g, max_ctx * QG, -3, 3);
  const std::vector<uint16_t> kn = rand_bf16(g, max_ctx * KN, -2, 2);
  const std::vector<uint16_t> vn = rand_bf16(g, max_ctx * KN, -2, 2);
  const std::vector<uint16_t> iqk = rand_bf16(g, max_ctx * IQK, -2, 2);
  const std::vector<uint16_t> qw = rand_bf16(g, D, -0.3, 0.3), kw = rand_bf16(g, D, -0.3, 0.3);
  const std::vector<uint16_t> iqw = rand_bf16(g, ID, -0.3, 0.3), ikw = rand_bf16(g, ID, -0.3, 0.3);
  DevBuf<uint16_t> dqg(qg), dkn(kn), dvn(vn), diqk(iqk), dqw(qw), dkw(kw), diqw(iqw), dikw(ikw);
  DevBuf<uint8_t> wsA(qsa_workspace_bytes(1, max_ctx, c)), wsB(qsa_workspace_bytes(1, max_ctx, c));
  DevBuf<uint16_t> outA(steps * OUT), outB(OUT);
  QsaDev A(c, max_ctx), B(c, max_ctx);

  for (int pos = 0; pos < steps; ++pos)
    LAUNCH_OK(launch_qsa_step(dqg.p + pos * QG, dkn.p + pos * KN, dvn.p + pos * KN, diqk.p + pos * IQK, dqw.p, dkw.p,
                              diqw.p, dikw.p, A.kc.p, A.vc.p, A.ikc.p, outA.p + pos * OUT, nullptr, nullptr, wsA.p, 1,
                              pos, max_ctx, c, nullptr));
  SYNC_OK();

  // Static input slots the graph reads; refreshed before each replay.
  DevBuf<uint16_t> sq(QG), sk(KN), sv(KN), si(IQK);
  DevBuf<int32_t> dpos(std::vector<int32_t>{0});
  cudaStream_t st;
  CUDA_OK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  cudaGraph_t graph;
  cudaGraphExec_t exec;
  CUDA_OK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
  const int e1 = launch_qsa_decode_devpos(sq.p, sk.p, sv.p, si.p, dqw.p, dkw.p, diqw.p, dikw.p, B.kc.p, B.vc.p, B.ikc.p,
                                          outB.p, wsB.p, dpos.p, max_ctx, c, st);
  const int e2 = launch_advance_pos(dpos.p, 1, st);
  CUDA_OK(cudaStreamEndCapture(st, &graph));
  BF_REQUIRE(e1 == 0 && e2 == 0, "capture launches returned %d / %d", e1, e2);
  if (e1 || e2) return;
  CUDA_OK(cudaGraphInstantiate(&exec, graph, 0));
  std::vector<uint16_t> gotB;
  for (int pos = 0; pos < steps; ++pos) {
    CUDA_OK(cudaMemcpyAsync(sq.p, dqg.p + pos * QG, QG * 2, cudaMemcpyDeviceToDevice, st));
    CUDA_OK(cudaMemcpyAsync(sk.p, dkn.p + pos * KN, KN * 2, cudaMemcpyDeviceToDevice, st));
    CUDA_OK(cudaMemcpyAsync(sv.p, dvn.p + pos * KN, KN * 2, cudaMemcpyDeviceToDevice, st));
    CUDA_OK(cudaMemcpyAsync(si.p, diqk.p + pos * IQK, IQK * 2, cudaMemcpyDeviceToDevice, st));
    CUDA_OK(cudaGraphLaunch(exec, st));
    CUDA_OK(cudaStreamSynchronize(st));
    const std::vector<uint16_t> o = outB.get();
    gotB.insert(gotB.end(), o.begin(), o.end());
  }
  check_bits("graph devpos out == host pos0 out (44 steps)", gotB, outA.get());
  check_bits("graph devpos k cache == host", B.kc.get(), A.kc.get());
  check_bits("graph devpos v cache == host", B.vc.get(), A.vc.get());
  check_bits("graph devpos idx k cache == host", B.ikc.get(), A.ikc.get());
  check_bits("d_pos advanced to 44", dpos.get(), std::vector<int32_t>{steps});

  // Past the end of the cache: zeros out, caches untouched.
  const int32_t past = max_ctx;
  CUDA_OK(cudaMemcpy(dpos.p, &past, sizeof past, cudaMemcpyHostToDevice));
  CUDA_OK(cudaGraphLaunch(exec, st));
  CUDA_OK(cudaStreamSynchronize(st));
  check_bits("d_pos >= max_ctx -> zero output", outB.get(), std::vector<uint16_t>(OUT, 0));
  check_bits("d_pos >= max_ctx -> k cache untouched", B.kc.get(), A.kc.get());
  CUDA_OK(cudaGraphExecDestroy(exec));
  CUDA_OK(cudaGraphDestroy(graph));
  CUDA_OK(cudaStreamDestroy(st));
}

// =============================================================================================
// PLE
// =============================================================================================
static long long py_mod(long long a, long long m) {
  long long r = a % m;
  return r < 0 ? r + m : r;
}

static void test_ple_gather() {
  std::printf("[ple gather]\n");
  Rng g(61);
  const int heads = 4, hd = 16, max_n = 3, n_shards = 3, rows = 5;
  const long long rps = 50;
  const std::vector<int64_t> vocab = {37, 41, 43, 29}, offsets = {0, 37, 78, 121};
  const std::vector<int32_t> order = {2, 2, 3, 3};
  const std::vector<int64_t> mult = {static_cast<int64_t>(0x9E3779B97F4A7C15ull), 1000003LL,
                                     static_cast<int64_t>(0xC2B2AE3D27D4EB4Full)};
  std::vector<std::vector<uint8_t>> W(n_shards), S(n_shards);
  std::vector<float> gs(n_shards);
  std::vector<DevBuf<uint8_t>*> dW, dS;
  std::vector<const uint8_t*> pw, ps;
  for (int s = 0; s < n_shards; ++s) {
    W[s].resize(size_t(rps) * hd / 2);
    for (auto& b : W[s]) b = uint8_t(g.next() & 0xff);
    S[s].resize(size_t(rps) * hd / 16);
    for (auto& b : S[s]) b = rand_e4m3_scale(g);
    gs[s] = float(g.uni(0.01, 0.1));
    dW.push_back(new DevBuf<uint8_t>(W[s]));
    dS.push_back(new DevBuf<uint8_t>(S[s]));
    pw.push_back(dW.back()->p);
    ps.push_back(dS.back()->p);
  }
  std::vector<int32_t> ngram(size_t(rows) * max_n);
  for (auto& t : ngram) t = int32_t(g.below(248320));
  DevBuf<const uint8_t*> dpw(pw), dps(ps);
  DevBuf<float> dgs(gs);
  DevBuf<int64_t> dmult(mult), doff(offsets), dvoc(vocab);
  DevBuf<int32_t> dord(order), dng(ngram);
  DevBuf<uint16_t> emb(size_t(rows) * heads * hd);
  PleTable t;
  t.shard_weight = dpw.p;
  t.shard_scale = dps.p;
  t.shard_global_scale = dgs.p;
  t.multipliers = dmult.p;
  t.offsets = doff.p;
  t.vocab_sizes = dvoc.p;
  t.head_order = dord.p;
  t.heads = heads;
  t.head_dim = hd;
  t.max_n = max_n;
  t.n_shards = n_shards;
  t.rows_per_shard = rps;
  const int err = launch_ple_gather(dng.p, t, emb.p, rows, nullptr);
  BF_REQUIRE(err == 0, "launch_ple_gather -> %d", err);
  SYNC_OK();
  std::vector<uint16_t> ref(size_t(rows) * heads * hd);
  for (int r = 0; r < rows; ++r)
    for (int h = 0; h < heads; ++h) {
      uint64_t mix = 0;
      for (int i = 0; i < order[h]; ++i)
        mix ^= uint64_t(int64_t(ngram[size_t(r) * max_n + i])) * uint64_t(mult[i]);
      const long long index = offsets[h] + py_mod(static_cast<long long>(mix), vocab[h]);
      const int shard = int(index / rps);
      const long long row = index % rps;
      for (int d = 0; d < hd; ++d) {
        const uint32_t code = (W[shard][size_t(row) * hd / 2 + d / 2] >> ((d & 1) * 4)) & 15u;
        const float v = float(h_fp4(code) * h_e4m3(S[shard][size_t(row) * hd / 16 + d / 16])) * gs[shard];
        ref[(size_t(r) * heads + h) * hd + d] = h_f2bf(v);
      }
    }
  check_bits("ple gather (hash + NVFP4 decode)", emb.get(), ref);
  for (auto* p : dW) delete p;
  for (auto* p : dS) delete p;
}

struct PleMixHost {
  int S, D, taps, dil;
  std::vector<uint16_t> keys, vals, h, tail;
  std::vector<float> nk, nq, nc, cw;
};

// Returns h_out; `tail` is advanced like the kernel's.
static std::vector<double> ref_ple_mix(const PleMixHost& p, int rows, float eps, std::vector<double>& tail_out) {
  const int S = p.S, D = p.D, w = S * D, nt = (p.taps - 1) * p.dil;
  std::vector<double> gated(size_t(rows) * w), pss(size_t(rows) * S), nrow(size_t(rows) * w), hout(size_t(rows) * w);
  for (int r = 0; r < rows; ++r)
    for (int s = 0; s < S; ++s) {
      const size_t row = size_t(r) * w + size_t(s) * D;
      double kss = 0, qss = 0;
      for (int d = 0; d < D; ++d) {
        kss += std::pow(h_bf2f(p.keys[row + d]), 2);
        qss += std::pow(h_bf2f(p.h[row + d]), 2);
      }
      const double kr = 1.0 / std::sqrt(kss / D + eps), qr = 1.0 / std::sqrt(qss / D + eps);
      double dot = 0;
      for (int d = 0; d < D; ++d) {
        const double kn = rb(h_bf2f(p.keys[row + d]) * kr * p.nk[s * D + d]);
        const double qn = rb(h_bf2f(p.h[row + d]) * qr * p.nq[s * D + d]);
        dot += rb(kn * qn);
      }
      double gate = rb(rb(dot) / std::sqrt(double(D)));
      const double mag = std::sqrt(std::max(std::fabs(gate), 1e-6));
      gate = rb(gate > 0 ? mag : (gate < 0 ? -mag : 0.0));
      const double sg = rb(sigm(gate));
      double gss = 0;
      for (int d = 0; d < D; ++d) {
        const double gv = rb(sg * h_bf2f(p.vals[size_t(r) * D + d]));
        gated[row + d] = gv;
        gss += gv * gv;
      }
      pss[size_t(r) * S + s] = gss;
    }
  for (int r = 0; r < rows; ++r)
    for (int e = 0; e < w; ++e) {
      const double rinv = 1.0 / std::sqrt(pss[size_t(r) * S + e / D] / D + eps);
      nrow[size_t(r) * w + e] = rb(gated[size_t(r) * w + e] * rinv * p.nc[e]);
    }
  for (int r = 0; r < rows; ++r)
    for (int e = 0; e < w; ++e) {
      double acc = 0;
      for (int t = 0; t < p.taps; ++t) {
        const int at = r + t * p.dil;
        const double xv = at < nt ? h_bf2f(p.tail[size_t(at) * w + e]) : nrow[size_t(at - nt) * w + e];
        acc += double(p.cw[size_t(e) * p.taps + t]) * xv;
      }
      const double act = rb(silu(rb(acc)));
      const double ple = rb(gated[size_t(r) * w + e] + act);
      hout[size_t(r) * w + e] = h_bf2f(p.h[size_t(r) * w + e]) + ple;
    }
  tail_out.assign(size_t(nt) * w, 0.0);
  for (int i = 0; i < nt; ++i)
    for (int e = 0; e < w; ++e) {
      const int src = rows + i;
      tail_out[size_t(i) * w + e] = src < nt ? h_bf2f(p.tail[size_t(src) * w + e]) : nrow[size_t(src - nt) * w + e];
    }
  return hout;
}

static void test_ple_mix() {
  std::printf("[ple mix]\n");
  Rng g(71);
  PleMixHost p;
  p.S = 4;
  p.D = 64;
  p.taps = 4;
  p.dil = 2;
  const int rows = 2, w = p.S * p.D, nt = (p.taps - 1) * p.dil;
  const float eps = 1e-6f;
  p.keys = rand_bf16(g, size_t(rows) * w, -2, 2);
  p.vals = rand_bf16(g, size_t(rows) * p.D, -2, 2);
  p.h = rand_bf16(g, size_t(rows) * w, -2, 2);
  p.tail = rand_bf16(g, size_t(nt) * w, -1, 1);
  p.nk = rand_f32(g, w, 0.5, 1.5);
  p.nq = rand_f32(g, w, 0.5, 1.5);
  p.nc = rand_f32(g, w, 0.5, 1.5);
  p.cw = rand_f32(g, size_t(w) * p.taps, -0.5, 0.5);
  DevBuf<uint16_t> keys(p.keys), vals(p.vals), h(p.h), tailA(p.tail), tailB(p.tail), hA(size_t(rows) * w),
      hB(size_t(rows) * w);
  DevBuf<float> nk(p.nk), nq(p.nq), nc(p.nc), cw(p.cw);
  DevBuf<uint8_t> ws(ple_mix_workspace_bytes(rows, p.S, p.D));
  LAUNCH_OK(launch_ple_mix(keys.p, vals.p, h.p, nk.p, nq.p, nc.p, cw.p, tailA.p, hA.p, ws.p, eps, rows, p.S, p.D,
                           p.taps, p.dil, nullptr));
  SYNC_OK();
  std::vector<double> tail_ref;
  const std::vector<double> href = ref_ple_mix(p, rows, eps, tail_ref);
  const std::vector<uint16_t> hgot = hA.get(), tgot = tailA.get();
  check_close("ple h_out (gate + dilated conv + residual)", to_f(hgot), href, 1e-2, 2e-2);
  check_close("ple advanced tail", to_f(tgot), tail_ref, 1e-2, 2e-2);
  check_bits("ple tail shift keeps older rows exactly", slice(tgot, 0, size_t(nt - rows) * w),
             slice(p.tail, size_t(rows) * w, size_t(nt - rows) * w));
  for (int r = 0; r < rows; ++r)
    LAUNCH_OK(launch_ple_mix(keys.p + size_t(r) * w, vals.p + size_t(r) * p.D, h.p + size_t(r) * w, nk.p, nq.p, nc.p,
                             cw.p, tailB.p, hB.p + size_t(r) * w, ws.p, eps, 1, p.S, p.D, p.taps, p.dil, nullptr));
  SYNC_OK();
  check_bits("ple h_out rows=2 == 2 x rows=1", hB.get(), hgot);
  check_bits("ple tail rows=2 == 2 x rows=1", tailB.get(), tgot);
}

// launch_ple_step must equal the explicit gather -> GEMV -> mix chain.
static void test_ple_step() {
  std::printf("[ple step]\n");
  Rng g(81);
  const int heads = 4, hd = 16, S = 4, D = 64, rows = 2, taps = 4, dil = 1, emb_dim = heads * hd, w = S * D;
  const int nt = (taps - 1) * dil;
  const long long rps = 40;
  std::vector<uint8_t> W(size_t(rps) * hd / 2), Sc(size_t(rps) * hd / 16);
  for (auto& b : W) b = uint8_t(g.next() & 0xff);
  for (auto& b : Sc) b = rand_e4m3_scale(g);
  DevBuf<uint8_t> dW(W), dS(Sc);
  DevBuf<const uint8_t*> dpw(std::vector<const uint8_t*>{dW.p}), dps(std::vector<const uint8_t*>{dS.p});
  DevBuf<float> dgs(std::vector<float>{0.05f});
  DevBuf<int64_t> dmult(std::vector<int64_t>{31, 1000003, 7919}), doff(std::vector<int64_t>{0, 10, 20, 30}),
      dvoc(std::vector<int64_t>{10, 10, 10, 10});
  DevBuf<int32_t> dord(std::vector<int32_t>{1, 2, 3, 2});
  std::vector<int32_t> ngram(size_t(rows) * 3);
  for (auto& t : ngram) t = int32_t(g.below(1000));
  DevBuf<int32_t> dng(ngram);
  PleTable t;
  t.shard_weight = dpw.p;
  t.shard_scale = dps.p;
  t.shard_global_scale = dgs.p;
  t.multipliers = dmult.p;
  t.offsets = doff.p;
  t.vocab_sizes = dvoc.p;
  t.head_order = dord.p;
  t.heads = heads;
  t.head_dim = hd;
  t.max_n = 3;
  t.n_shards = 1;
  t.rows_per_shard = rps;
  HostWeight kp = make_weight(g, WeightFormat::BF16, w, emb_dim, 0.2), vp = make_weight(g, WeightFormat::BF16, D, emb_dim, 0.2);
  DevWeight dkp(kp), dvp(vp);
  const std::vector<uint16_t> hh = rand_bf16(g, size_t(rows) * w, -2, 2), tail0 = rand_bf16(g, size_t(nt) * w, -1, 1);
  DevBuf<uint16_t> h(hh), tailA(tail0), tailB(tail0), hA(size_t(rows) * w), hB(size_t(rows) * w);
  DevBuf<float> nk(rand_f32(g, w, 0.5, 1.5)), nq(rand_f32(g, w, 0.5, 1.5)), nc(rand_f32(g, w, 0.5, 1.5)),
      cw(rand_f32(g, size_t(w) * taps, -0.5, 0.5));
  DevBuf<uint8_t> ws(ple_step_workspace_bytes(rows, S, D, emb_dim));
  LAUNCH_OK(launch_ple_step(dng.p, t, dkp.view, dvp.view, h.p, nk.p, nq.p, nc.p, cw.p, tailA.p, hA.p, ws.p, 1e-6f, rows,
                            S, D, taps, dil, nullptr));
  DevBuf<uint16_t> emb(size_t(rows) * emb_dim), keys(size_t(rows) * w), vals(size_t(rows) * D);
  DevBuf<uint8_t> mws(ple_mix_workspace_bytes(rows, S, D));
  LAUNCH_OK(launch_ple_gather(dng.p, t, emb.p, rows, nullptr));
  LAUNCH_OK(launch_gemv(dkp.view, emb.p, keys.p, nullptr, rows, w, emb_dim, nullptr));
  LAUNCH_OK(launch_gemv(dvp.view, emb.p, vals.p, nullptr, rows, D, emb_dim, nullptr));
  LAUNCH_OK(launch_ple_mix(keys.p, vals.p, h.p, nk.p, nq.p, nc.p, cw.p, tailB.p, hB.p, mws.p, 1e-6f, rows, S, D, taps,
                           dil, nullptr));
  SYNC_OK();
  check_bits("ple_step h_out == gather/gemv/mix chain", hA.get(), hB.get());
  check_bits("ple_step tail == gather/gemv/mix chain", tailA.get(), tailB.get());
}

// =============================================================================================
// MoE
// =============================================================================================
static void ref_route(const std::vector<uint16_t>& logits, int rows, int E, int top_k, std::vector<int32_t>& ids,
                      std::vector<double>& wts) {
  ids.assign(size_t(rows) * top_k, -1);
  wts.assign(size_t(rows) * top_k, 0.0);
  for (int r = 0; r < rows; ++r) {
    std::vector<int> order(E);
    for (int i = 0; i < E; ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
      return h_bf2f(logits[size_t(r) * E + a]) > h_bf2f(logits[size_t(r) * E + b]);
    });
    const double hi = h_bf2f(logits[size_t(r) * E + order[0]]);
    double sum = 0;
    for (int j = 0; j < top_k; ++j) sum += std::exp(h_bf2f(logits[size_t(r) * E + order[j]]) - hi);
    for (int j = 0; j < top_k; ++j) {
      ids[size_t(r) * top_k + j] = order[j];
      wts[size_t(r) * top_k + j] = std::exp(h_bf2f(logits[size_t(r) * E + order[j]]) - hi) / sum;
    }
  }
}

static void test_moe_route() {
  std::printf("[moe route]\n");
  Rng g(91);
  const int rows = 6, E = 256;
  std::vector<uint16_t> logits = rand_bf16(g, size_t(rows) * E, -4, 4);
  logits[3] = logits[10] = h_f2bf(9.0f);                 // tie at the top: lower id first
  logits[E + 200] = logits[E + 7] = h_f2bf(-3.9f);       // irrelevant low tie
  for (int i = 0; i < E; ++i) logits[2 * E + i] = h_f2bf(1.0f);  // all tied: ids 0..k-1
  DevBuf<uint16_t> dl(logits);
  for (int top_k : {4, 8}) {
    DevBuf<int32_t> picks(size_t(rows) * top_k);
    DevBuf<uint16_t> wts(size_t(rows) * top_k);
    LAUNCH_OK(launch_moe_route(dl.p, picks.p, wts.p, rows, E, top_k, nullptr));
    SYNC_OK();
    std::vector<int32_t> rid;
    std::vector<double> rw;
    ref_route(logits, rows, E, top_k, rid, rw);
    char nm[64];
    std::snprintf(nm, sizeof nm, "route top_k=%d expert ids", top_k);
    check_bits(nm, picks.get(), rid);
    std::snprintf(nm, sizeof nm, "route top_k=%d weights", top_k);
    check_close(nm, to_f(wts.get()), rw, 1e-3, 8e-3);
  }
  BF_REQUIRE(launch_moe_route(dl.p, nullptr, nullptr, rows, E, 9, nullptr) != 0, "top_k > 8 must be rejected");
}

struct HostExperts {
  std::vector<HostWeight> gate, up, down;
};

static void test_moe_forward_case(int top_k, uint64_t seed) {
  std::printf("  moe forward top_k=%d\n", top_k);
  Rng g(seed);
  const int E = 16, H = 256, I = 128, SI = 128, rows = 3;
  HostExperts hx;
  std::vector<DevWeight*> dev;
  std::vector<const uint8_t*> gw, gsc, uw, usc, dw, dsc;
  std::vector<float> ggs, ugs, dgs;
  for (int e = 0; e < E; ++e) {
    hx.gate.push_back(make_weight(g, WeightFormat::NVFP4, I, H));
    hx.up.push_back(make_weight(g, WeightFormat::NVFP4, I, H));
    hx.down.push_back(make_weight(g, WeightFormat::NVFP4, H, I));
    hx.gate.back().gs *= 6.0f;  // larger activations so SwiGLU is not degenerate
    hx.up.back().gs *= 6.0f;
    for (HostWeight* hw : {&hx.gate.back(), &hx.up.back(), &hx.down.back()}) dev.push_back(new DevWeight(*hw));
    gw.push_back(dev[dev.size() - 3]->w.p);
    gsc.push_back(dev[dev.size() - 3]->s.p);
    ggs.push_back(hx.gate.back().gs);
    uw.push_back(dev[dev.size() - 2]->w.p);
    usc.push_back(dev[dev.size() - 2]->s.p);
    ugs.push_back(hx.up.back().gs);
    dw.push_back(dev[dev.size() - 1]->w.p);
    dsc.push_back(dev[dev.size() - 1]->s.p);
    dgs.push_back(hx.down.back().gs);
  }
  DevBuf<const uint8_t*> d_gw(gw), d_gs(gsc), d_uw(uw), d_us(usc), d_dw(dw), d_ds(dsc);
  DevBuf<float> d_ggs(ggs), d_ugs(ugs), d_dgs(dgs);
  ExpertTable tb;
  tb.gate_w = d_gw.p;
  tb.gate_s = d_gs.p;
  tb.gate_gs = d_ggs.p;
  tb.up_w = d_uw.p;
  tb.up_s = d_us.p;
  tb.up_gs = d_ugs.p;
  tb.down_w = d_dw.p;
  tb.down_s = d_ds.p;
  tb.down_gs = d_dgs.p;
  tb.num_experts = E;

  const HostWeight sg = make_weight(g, WeightFormat::BF16, SI, H, 0.1), su = make_weight(g, WeightFormat::BF16, SI, H, 0.1),
                   sd = make_weight(g, WeightFormat::BF16, H, SI, 0.1), seg = make_weight(g, WeightFormat::BF16, 1, H, 0.1);
  DevWeight dsg(sg), dsu(su), dsd(sd), dseg(seg);

  const std::vector<uint16_t> x = rand_bf16(g, size_t(rows) * H, -1, 1);
  const std::vector<uint16_t> logits = rand_bf16(g, size_t(rows) * E, -3, 3);
  DevBuf<uint16_t> dx(x), dl(logits), wts(size_t(rows) * top_k), out(size_t(rows) * H), out1(size_t(rows) * H);
  DevBuf<int32_t> picks(size_t(rows) * top_k);
  DevBuf<uint8_t> ws(moe_workspace_bytes(rows, H, I, SI, top_k));
  LAUNCH_OK(launch_moe_route(dl.p, picks.p, wts.p, rows, E, top_k, nullptr));
  LAUNCH_OK(launch_moe_nvfp4_forward(dx.p, picks.p, wts.p, tb, dsg.view, dsu.view, dsd.view, dseg.view, out.p, ws.p,
                                     rows, H, I, SI, top_k, nullptr));
  SYNC_OK();
  const std::vector<int32_t> pk = picks.get();
  const std::vector<uint16_t> wv = wts.get(), got = out.get();

  std::vector<double> ref(size_t(rows) * H);
  for (int r = 0; r < rows; ++r) {
    const std::vector<uint16_t> xr = slice(x, size_t(r) * H, H);
    std::vector<double> sum(H, 0.0);
    for (int j = 0; j < top_k; ++j) {
      const int e = pk[size_t(r) * top_k + j];
      const std::vector<double> gg = ref_gemv(hx.gate[e], xr, 1), uu = ref_gemv(hx.up[e], xr, 1);
      std::vector<uint16_t> hb(I);
      for (int i = 0; i < I; ++i) hb[i] = h_f2bf(float(silu(gg[i]) * uu[i]));
      const std::vector<double> eo = ref_gemv(hx.down[e], hb, 1);
      for (int d = 0; d < H; ++d) sum[d] += rb(rb(eo[d]) * h_bf2f(wv[size_t(r) * top_k + j]));
    }
    const std::vector<double> sgv = ref_gemv(sg, xr, 1), suv = ref_gemv(su, xr, 1), segv = ref_gemv(seg, xr, 1);
    std::vector<uint16_t> sa(SI);
    for (int i = 0; i < SI; ++i) sa[i] = h_f2bf(float(rb(rb(silu(rb(sgv[i]))) * rb(suv[i]))));
    const std::vector<double> so = ref_gemv(sd, sa, 1);
    const double gate = rb(sigm(rb(segv[0])));
    for (int d = 0; d < H; ++d) ref[size_t(r) * H + d] = rb(sum[d]) + rb(rb(so[d]) * gate);
  }
  char nm[80];
  std::snprintf(nm, sizeof nm, "moe out top_k=%d (routed NVFP4 + shared)", top_k);
  check_close(nm, to_f(got), ref, 1e-2, 3e-2);

  for (int r = 0; r < rows; ++r)
    LAUNCH_OK(launch_moe_nvfp4_forward(dx.p + size_t(r) * H, picks.p + size_t(r) * top_k, wts.p + size_t(r) * top_k, tb,
                                       dsg.view, dsu.view, dsd.view, dseg.view, out1.p + size_t(r) * H, ws.p, 1, H, I,
                                       SI, top_k, nullptr));
  SYNC_OK();
  std::snprintf(nm, sizeof nm, "moe top_k=%d rows=3 == 3 x rows=1", top_k);
  check_bits(nm, out1.get(), got);
  for (auto* p : dev) delete p;
}

static void test_moe_forward() {
  std::printf("[moe forward]\n");
  test_moe_forward_case(4, 101);
  test_moe_forward_case(8, 102);
}

// =============================================================================================
// Argmax
// =============================================================================================
static void test_argmax() {
  std::printf("[argmax]\n");
  Rng g(111);
  const int rows = 4, vocab = 248320;
  std::vector<uint16_t> l = rand_bf16(g, size_t(rows) * vocab, -10, 10);
  l[7] = l[200000] = h_f2bf(50.0f);                                  // tie -> 7
  l[size_t(1) * vocab + vocab - 1] = h_f2bf(50.0f);                  // last index
  for (int i = 0; i < vocab; ++i) l[size_t(2) * vocab + i] = 0x8000;  // all -0 ...
  l[size_t(2) * vocab + 5] = 0x0000;                                 // ... one +0: still index 0
  DevBuf<uint16_t> dl(l);
  DevBuf<int32_t> ids(rows);
  LAUNCH_OK(launch_argmax_bf16(dl.p, ids.p, rows, vocab, nullptr));
  SYNC_OK();
  std::vector<int32_t> ref(rows);
  for (int r = 0; r < rows; ++r) {
    int best = 0;
    for (int i = 1; i < vocab; ++i)
      if (h_bf2f(l[size_t(r) * vocab + i]) > h_bf2f(l[size_t(r) * vocab + best])) best = i;
    ref[r] = best;
  }
  BF_REQUIRE(ref[0] == 7 && ref[1] == vocab - 1 && ref[2] == 0, "reference argmax self-check");
  check_bits("argmax ids (lowest-index ties, -0 == +0)", ids.get(), ref);
}

// =============================================================================================
// Sustained bandwidth (reported, never fails).  Weights are filled on the device and rotated
// across enough copies / experts that each iteration streams from DRAM, not L2.  Iterations are
// captured into one CUDA Graph so launch overhead is excluded.
// =============================================================================================
__global__ void bench_fill_kernel(uint32_t* p, size_t words, uint32_t seed) {
  for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < words; i += size_t(gridDim.x) * blockDim.x) {
    uint32_t z = static_cast<uint32_t>(i) * 0x9E3779B1u + seed;
    z ^= z >> 15;
    z *= 0x2C1B3C6Du;
    z ^= z >> 12;
    p[i] = z;
  }
}
__global__ void bench_fill_f32_kernel(float* p, size_t n, float v) {
  for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) p[i] = v;
}
static void bench_fill(void* p, size_t bytes, uint32_t seed) {
  bench_fill_kernel<<<1024, 256>>>(static_cast<uint32_t*>(p), bytes / 4, seed);
  CUDA_OK(cudaGetLastError());
}

// Captures `iters` calls of body(i) into a graph, warms it once, then times one replay.
template <class F>
static double bench_graph_ms(int iters, F&& body) {
  cudaStream_t st;
  CUDA_OK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  cudaGraph_t graph;
  cudaGraphExec_t exec;
  CUDA_OK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
  int err = 0;
  for (int i = 0; i < iters && !err; ++i) err = body(i, st);
  CUDA_OK(cudaStreamEndCapture(st, &graph));
  BF_REQUIRE(err == 0, "bench launch returned %d", err);
  CUDA_OK(cudaGraphInstantiate(&exec, graph, 0));
  CUDA_OK(cudaGraphLaunch(exec, st));
  CUDA_OK(cudaStreamSynchronize(st));
  cudaEvent_t e0, e1;
  CUDA_OK(cudaEventCreate(&e0));
  CUDA_OK(cudaEventCreate(&e1));
  CUDA_OK(cudaEventRecord(e0, st));
  CUDA_OK(cudaGraphLaunch(exec, st));
  CUDA_OK(cudaEventRecord(e1, st));
  CUDA_OK(cudaEventSynchronize(e1));
  float ms = 0.0f;
  CUDA_OK(cudaEventElapsedTime(&ms, e0, e1));
  CUDA_OK(cudaEventDestroy(e0));
  CUDA_OK(cudaEventDestroy(e1));
  CUDA_OK(cudaGraphExecDestroy(exec));
  CUDA_OK(cudaGraphDestroy(graph));
  CUDA_OK(cudaStreamDestroy(st));
  return double(ms);
}

static void bench_report(const char* name, double bytes_per_iter, int iters, double ms) {
  const double us = ms * 1e3 / iters;
  const double gbs = bytes_per_iter * iters / (ms * 1e-3) / 1e9;
  std::printf("    %-46s %9.1f us/iter %8.1f GB/s  (%5.1f%% of GB10 273 GB/s)\n", name, us, gbs, 100.0 * gbs / 273.0);
}

static void bench_bandwidth(int iters) {
  std::printf("[bandwidth] %d iterations per kernel, CUDA Graph replay, PDL %s\n", iters,
              pdl_enabled() ? "on" : "off");
  // W8A16 lm_head [248320, 2048].
  {
    const int N = 248320, K = 2048;
    DevBuf<int8_t> w(size_t(N) * K);
    DevBuf<float> rs(static_cast<size_t>(N));
    Rng g(7);
    DevBuf<uint16_t> x(rand_bf16(g, K, -1, 1)), y(static_cast<size_t>(N));
    bench_fill(w.p, size_t(N) * K, 1u);
    bench_fill_f32_kernel<<<256, 256>>>(rs.p, size_t(N), 1e-3f);
    SYNC_OK();
    const double bytes = double(N) * K + 4.0 * N + 2.0 * N;
    const double ms = bench_graph_ms(iters, [&](int, cudaStream_t st) {
      return launch_gemv_w8a16(x.p, w.p, rs.p, y.p, nullptr, 1, N, K, st);
    });
    bench_report("w8a16 lm_head [248320, 2048] rows=1", bytes, iters, ms);
  }
  // MXFP8 GDN in_proj_qkv [8192, 2048], 16 rotating copies.
  {
    const int N = 8192, K = 2048, copies = 16;
    const size_t wb = size_t(N) * K, sb = size_t(N) * (K / 32);
    DevBuf<uint8_t> w(wb * copies), sc(sb * copies);
    Rng g(8);
    DevBuf<uint16_t> x(rand_bf16(g, K, -1, 1)), y(static_cast<size_t>(N));
    bench_fill(w.p, wb * copies, 2u);
    CUDA_OK(cudaMemset(sc.p, 127, sb * copies));  // UE8M0 1.0
    SYNC_OK();
    const double bytes = double(wb + sb);
    const double ms = bench_graph_ms(iters, [&](int i, cudaStream_t st) {
      const size_t c = size_t(i % copies);
      return launch_gemv_mxfp8(x.p, w.p + c * wb, sc.p + c * sb, y.p, nullptr, 1, N, K, st);
    });
    bench_report("mxfp8 gdn in_proj_qkv [8192, 2048] rows=1", bytes, iters, ms);
  }
  // NVFP4 MoE: 256 experts, hidden 2048, inter 512, top_k 8 (routed only); expert set rotates.
  {
    const int E = 256, Hd = 2048, I = 512, top_k = 8, sets = E / top_k;
    const size_t gw = size_t(I) * Hd / 2, gsb = size_t(I) * Hd / 16;  // gate / up
    const size_t dwb = size_t(Hd) * I / 2, dsb = size_t(Hd) * I / 16;  // down
    DevBuf<uint8_t> wgt(size_t(E) * (2 * gw + dwb)), scl(size_t(E) * (2 * gsb + dsb));
    bench_fill(wgt.p, wgt.n, 3u);
    CUDA_OK(cudaMemset(scl.p, 0x38, scl.n));  // E4M3 1.0
    std::vector<const uint8_t*> pgw(E), pgs(E), puw(E), pus(E), pdw(E), pds(E);
    for (int e = 0; e < E; ++e) {
      uint8_t* wb = wgt.p + size_t(e) * (2 * gw + dwb);
      uint8_t* sb = scl.p + size_t(e) * (2 * gsb + dsb);
      pgw[e] = wb;
      puw[e] = wb + gw;
      pdw[e] = wb + 2 * gw;
      pgs[e] = sb;
      pus[e] = sb + gsb;
      pds[e] = sb + 2 * gsb;
    }
    DevBuf<const uint8_t*> d_gw(pgw), d_gs(pgs), d_uw(puw), d_us(pus), d_dw(pdw), d_ds(pds);
    DevBuf<float> d_g(std::vector<float>(E, 0.01f)), d_u(std::vector<float>(E, 0.01f)), d_d(std::vector<float>(E, 0.01f));
    ExpertTable tb;
    tb.gate_w = d_gw.p;
    tb.gate_s = d_gs.p;
    tb.gate_gs = d_g.p;
    tb.up_w = d_uw.p;
    tb.up_s = d_us.p;
    tb.up_gs = d_u.p;
    tb.down_w = d_dw.p;
    tb.down_s = d_ds.p;
    tb.down_gs = d_d.p;
    tb.num_experts = E;
    std::vector<int32_t> picks(size_t(sets) * top_k);
    for (int sidx = 0; sidx < sets; ++sidx)
      for (int j = 0; j < top_k; ++j) picks[size_t(sidx) * top_k + j] = (sidx * top_k + j * 37) % E;
    Rng g(9);
    DevBuf<int32_t> dpicks(picks);
    DevBuf<uint16_t> wts(std::vector<uint16_t>(size_t(sets) * top_k, h_f2bf(0.125f)));
    DevBuf<uint16_t> x(rand_bf16(g, Hd, -1, 1)), out(static_cast<size_t>(Hd));
    DevBuf<uint8_t> ws(moe_workspace_bytes(1, Hd, I, 0, top_k));
    SYNC_OK();
    const Weight none;
    const double bytes = double(top_k) * double(2 * gw + dwb + 2 * gsb + dsb);
    const double ms = bench_graph_ms(iters, [&](int i, cudaStream_t st) {
      const size_t sidx = size_t(i % sets);
      return launch_moe_nvfp4_forward(x.p, dpicks.p + sidx * top_k, wts.p + sidx * top_k, tb, none, none, none, none,
                                      out.p, ws.p, 1, Hd, I, 0, top_k, st);
    });
    bench_report("nvfp4 moe top_k=8 (E=256, 2048x512) rows=1", bytes, iters, ms);
  }
}

static void test_gemv_multi() {
  std::printf("[gemv multi-output]\n");
  Rng g(1041);
  const int K = 256;
  const int rows = 13;
  const std::vector<uint16_t> x = rand_bf16(g, size_t(rows) * K, -1.5, 1.5);
  DevBuf<uint16_t> dx(x);

  // 1. All-same-format 4-output group (QSA-like: big + medium + small + odd-N) for all 4 formats.
  const int ns[4] = {128, 64, 32, 37};
  for (WeightFormat fmt : {WeightFormat::BF16, WeightFormat::W8A16, WeightFormat::MXFP8, WeightFormat::NVFP4}) {
    HostWeight hw0 = make_weight(g, fmt, ns[0], K, 0.25);
    HostWeight hw1 = make_weight(g, fmt, ns[1], K, 0.25);
    HostWeight hw2 = make_weight(g, fmt, ns[2], K, 0.25);
    HostWeight hw3 = make_weight(g, fmt, ns[3], K, 0.25);
    DevWeight dw0(hw0), dw1(hw1), dw2(hw2), dw3(hw3);
    DevBuf<uint16_t> ym0(size_t(rows) * ns[0]), ym1(size_t(rows) * ns[1]), ym2(size_t(rows) * ns[2]),
        ym3(size_t(rows) * ns[3]);
    DevBuf<uint16_t> yr0(size_t(rows) * ns[0]), yr1(size_t(rows) * ns[1]), yr2(size_t(rows) * ns[2]),
        yr3(size_t(rows) * ns[3]);
    const Weight w0 = dw0.view, w1 = dw1.view, w2 = dw2.view, w3 = dw3.view;
    const MultiGemvOutput outs[4] = {{&w0, ym0.p, ns[0]}, {&w1, ym1.p, ns[1]}, {&w2, ym2.p, ns[2]}, {&w3, ym3.p, ns[3]}};
    LAUNCH_OK(launch_gemv_multi(dx.p, outs, 4, rows, K, nullptr));
    LAUNCH_OK(launch_gemv(w0, dx.p, yr0.p, nullptr, rows, ns[0], K, nullptr));
    LAUNCH_OK(launch_gemv(w1, dx.p, yr1.p, nullptr, rows, ns[1], K, nullptr));
    LAUNCH_OK(launch_gemv(w2, dx.p, yr2.p, nullptr, rows, ns[2], K, nullptr));
    LAUNCH_OK(launch_gemv(w3, dx.p, yr3.p, nullptr, rows, ns[3], K, nullptr));
    SYNC_OK();
    char nm[96];
    std::snprintf(nm, sizeof nm, "gemv_multi fmt=%d out0 == launch_gemv", int(fmt));
    check_bits(nm, ym0.get(), yr0.get());
    std::snprintf(nm, sizeof nm, "gemv_multi fmt=%d out1 == launch_gemv", int(fmt));
    check_bits(nm, ym1.get(), yr1.get());
    std::snprintf(nm, sizeof nm, "gemv_multi fmt=%d out2 == launch_gemv", int(fmt));
    check_bits(nm, ym2.get(), yr2.get());
    std::snprintf(nm, sizeof nm, "gemv_multi fmt=%d out3 == launch_gemv", int(fmt));
    check_bits(nm, ym3.get(), yr3.get());
  }

  // 2. Mixed-format GDN-like group: {NVFP4, NVFP4, BF16, BF16} + batch invariance (rows=13 vs 13x1).
  {
    HostWeight hw0 = make_weight(g, WeightFormat::NVFP4, 256, K, 0.25);
    HostWeight hw1 = make_weight(g, WeightFormat::NVFP4, 128, K, 0.25);
    HostWeight hw2 = make_weight(g, WeightFormat::BF16, 32, K, 0.25);
    HostWeight hw3 = make_weight(g, WeightFormat::BF16, 32, K, 0.25);
    DevWeight dw0(hw0), dw1(hw1), dw2(hw2), dw3(hw3);
    const Weight w0 = dw0.view, w1 = dw1.view, w2 = dw2.view, w3 = dw3.view;
    DevBuf<uint16_t> ym0(size_t(rows) * 256), ym1(size_t(rows) * 128), ym2(size_t(rows) * 32), ym3(size_t(rows) * 32);
    DevBuf<uint16_t> ys0(size_t(rows) * 256), ys1(size_t(rows) * 128), ys2(size_t(rows) * 32), ys3(size_t(rows) * 32);
    const MultiGemvOutput outs[4] = {{&w0, ym0.p, 256}, {&w1, ym1.p, 128}, {&w2, ym2.p, 32}, {&w3, ym3.p, 32}};
    LAUNCH_OK(launch_gemv_multi(dx.p, outs, 4, rows, K, nullptr));
    for (int r = 0; r < rows; ++r) {
      const MultiGemvOutput o1[4] = {{&w0, ys0.p + size_t(r) * 256, 256},
                                     {&w1, ys1.p + size_t(r) * 128, 128},
                                     {&w2, ys2.p + size_t(r) * 32, 32},
                                     {&w3, ys3.p + size_t(r) * 32, 32}};
      LAUNCH_OK(launch_gemv_multi(dx.p + size_t(r) * K, o1, 4, 1, K, nullptr));
    }
    SYNC_OK();
    check_bits("gemv_multi mixed NVFP4/BF16 out0 rows=13 == 13x1", ym0.get(), ys0.get());
    check_bits("gemv_multi mixed NVFP4/BF16 out1 rows=13 == 13x1", ym1.get(), ys1.get());
    check_bits("gemv_multi mixed NVFP4/BF16 out2 rows=13 == 13x1", ym2.get(), ys2.get());
    check_bits("gemv_multi mixed NVFP4/BF16 out3 rows=13 == 13x1", ym3.get(), ys3.get());
  }

  // 3. Large-K (K=4096) tiny-N BF16 pair exercising U==4 and cluster split-K (sk > 1).
  {
    const int Kbig = 4096, rbig = 5;
    const std::vector<uint16_t> xb = rand_bf16(g, size_t(rbig) * Kbig, -1.0, 1.0);
    DevBuf<uint16_t> dxb(xb);
    HostWeight hw0 = make_weight(g, WeightFormat::BF16, 32, Kbig, 0.15);
    HostWeight hw1 = make_weight(g, WeightFormat::BF16, 32, Kbig, 0.15);
    DevWeight dw0(hw0), dw1(hw1);
    const Weight w0 = dw0.view, w1 = dw1.view;
    DevBuf<uint16_t> ym0(size_t(rbig) * 32), ym1(size_t(rbig) * 32);
    DevBuf<uint16_t> yr0(size_t(rbig) * 32), yr1(size_t(rbig) * 32);
    const MultiGemvOutput outs[2] = {{&w0, ym0.p, 32}, {&w1, ym1.p, 32}};
    LAUNCH_OK(launch_gemv_multi(dxb.p, outs, 2, rbig, Kbig, nullptr));
    LAUNCH_OK(launch_gemv(w0, dxb.p, yr0.p, nullptr, rbig, 32, Kbig, nullptr));
    LAUNCH_OK(launch_gemv(w1, dxb.p, yr1.p, nullptr, rbig, 32, Kbig, nullptr));
    SYNC_OK();
    std::vector<double> r0d(size_t(rbig) * 32), r1d(size_t(rbig) * 32);
    const std::vector<uint16_t> gr0 = yr0.get(), gr1 = yr1.get();
    for (size_t i = 0; i < r0d.size(); ++i) {
      r0d[i] = h_bf2f(gr0[i]);
      r1d[i] = h_bf2f(gr1[i]);
    }
    check_close("gemv_multi K=4096 cluster split-K out0 == launch_gemv", to_f(ym0.get()), r0d, 1e-2, 1e-2);
    check_close("gemv_multi K=4096 cluster split-K out1 == launch_gemv", to_f(ym1.get()), r1d, 1e-2, 1e-2);
  }
}

static void test_hc_up_mix_gated() {
  std::printf("[hc_up_mix_gated fused]\n");
  Rng g(1042);
  const int S = 4, LR = 256;
  for (int D : {256, 269}) {
    for (WeightFormat fmt : {WeightFormat::BF16, WeightFormat::W8A16, WeightFormat::MXFP8, WeightFormat::NVFP4}) {
      HostWeight hw = make_weight(g, fmt, S * D, LR, 0.25);
      DevWeight dw(hw);
      const Weight w = dw.view;
      BF_REQUIRE(can_hc_up_mix_gated(w, LR), "can_hc_up_mix_gated fmt=%d should be true", int(fmt));
      const std::vector<int> row_cases = (D == 256) ? std::vector<int>{1, 8, 16, 48, 137} : std::vector<int>{1, 13};
      for (int rows : row_cases) {
        const std::vector<uint16_t> hc_low = rand_bf16(g, size_t(rows) * LR, -1.5, 1.5);
        const std::vector<uint16_t> normed = rand_bf16(g, size_t(rows) * S * D, -2.0, 2.0);
        DevBuf<uint16_t> dlow(hc_low), dnorm(normed);
        DevBuf<uint16_t> dfused(size_t(rows) * D), dup(size_t(rows) * S * D), dref(size_t(rows) * D);
        LAUNCH_OK(launch_hc_up_mix_gated(w, dlow.p, dnorm.p, dfused.p, rows, D, S, LR, nullptr));
        LAUNCH_OK(launch_gemv(w, dlow.p, dup.p, nullptr, rows, S * D, LR, nullptr));
        LAUNCH_OK(launch_hc_mix_gated(dnorm.p, dup.p, dref.p, rows, D, S, nullptr));
        SYNC_OK();
        char nm[96];
        std::snprintf(nm, sizeof nm, "hc_up_mix_gated D=%d fmt=%d rows=%d == gemv+mix_gated", D, int(fmt), rows);
        const std::vector<uint16_t> got = dfused.get(), ref = dref.get();
        std::vector<double> ref_d(ref.size());
        for (size_t i = 0; i < ref.size(); ++i) ref_d[i] = h_bf2f(ref[i]);
        check_close(nm, to_f(got), ref_d, 1e-3, 1e-2);

        // Batch invariance check on rows=48 (verifies 1-warp vs 4-warp CTA produces identical bits!).
        if (D == 256 && rows == 48) {
          DevBuf<uint16_t> d1(size_t(rows) * D);
          for (int r = 0; r < rows; ++r) {
            LAUNCH_OK(launch_hc_up_mix_gated(w, dlow.p + size_t(r) * LR, dnorm.p + size_t(r) * S * D,
                                             d1.p + size_t(r) * D, 1, D, S, LR, nullptr));
          }
          SYNC_OK();
          std::snprintf(nm, sizeof nm, "hc_up_mix_gated fmt=%d rows=48 == 48 x rows=1", int(fmt));
          check_bits(nm, got, d1.get());
        }
      }
    }
  }
}

int main(int argc, char** argv) {
  bool bench = false;
  for (int i = 1; i < argc; ++i)
    if (std::strcmp(argv[i], "--bench") == 0) bench = true;
  int dev = 0;
  CUDA_OK(cudaGetDevice(&dev));
  cudaDeviceProp prop{};
  CUDA_OK(cudaGetDeviceProperties(&prop, dev));
  std::printf("qwen4_kernels_test on %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);
  if (prop.major < 12) std::printf("  note: kernels target sm_120a / sm_121a; running on an older device\n");

  test_gemv();
  test_gemv_multi();
  test_embed();
  test_hc();
  test_hc_up_mix_gated();
  test_gdn();
  test_qsa();
  test_decode_state();
  test_qsa_devpos();
  test_ple_gather();
  test_ple_mix();
  test_ple_step();
  test_moe_route();
  test_moe_forward();
  test_argmax();
  SYNC_OK();
  bench_bandwidth(bench ? 200 : 10);
  SYNC_OK();

  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  std::fputs(g_failures ? "QWEN4 KERNELS: FAIL\n" : "QWEN4 KERNELS: PASS\n", stdout);
  return g_failures ? 1 : 0;
}
