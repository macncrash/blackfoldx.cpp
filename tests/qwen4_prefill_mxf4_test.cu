// Standalone verification for the Blackwell SM120a/SM121a prefill, 2-pass lm_head,
// 0-TV sampled speculative verification, and FP8 KV-cache QSA kernels.
//
// Build on DGX Spark (sm_121a) or RTX PRO 6000 (sm_120a):
//   nvcc -std=c++20 -O2 -arch=sm_121a -Iinclude -Ikernels/cuda \
//        tests/qwen4_prefill_mxf4_test.cu kernels/cuda/qwen4_prefill_mxf4.cu \
//        kernels/cuda/qwen4_gemv.cu kernels/cuda/qwen4_layers.cu \
//        -o qwen4_prefill_mxf4_test && ./qwen4_prefill_mxf4_test
#include "blackfold/qwen4_kernels.hpp"
#include "blackfold/qwen4_prefill_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <numeric>
#include <vector>

using namespace bf::qwen4;

static int g_checks = 0;
static int g_failures = 0;

#define BF_REQUIRE(cond, ...)                                                     \
  do {                                                                            \
    ++g_checks;                                                                   \
    if (!(cond)) {                                                                \
      ++g_failures;                                                               \
      std::fprintf(stderr, "  FAIL %s:%d: (%s) ", __FILE__, __LINE__, #cond);     \
      std::fprintf(stderr, __VA_ARGS__);                                          \
      std::fputc('\n', stderr);                                                   \
    }                                                                             \
  } while (0)

#define CUDA_OK(expr)                                                             \
  do {                                                                            \
    const cudaError_t e_ = (expr);                                                \
    if (e_ != cudaSuccess) {                                                      \
      std::fprintf(stderr, "FATAL %s:%d: %s -> %s\n", __FILE__, __LINE__, #expr,  \
                   cudaGetErrorString(e_));                                       \
      std::exit(2);                                                               \
    }                                                                             \
  } while (0)

#define LAUNCH_OK(expr)                                                           \
  do {                                                                            \
    const int e_ = (expr);                                                        \
    BF_REQUIRE(e_ == 0, "%s returned %d (%s)", #expr, e_,                         \
               cudaGetErrorString(static_cast<cudaError_t>(e_)));                 \
    if (e_ != 0) return;                                                          \
  } while (0)

#define SYNC_OK() CUDA_OK(cudaDeviceSynchronize())

// ---------------------------------------------------------------------------------------------
// Host numerics & RAII device buffer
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

static double h_e4m3(uint32_t c) {
  const uint32_t e = (c >> 3) & 15u, m = c & 7u;
  if (e == 15u && m == 7u) return NAN;
  const double v = e == 0u ? std::ldexp(double(m), -9) : std::ldexp(double(8 + m), int(e) - 10);
  return (c & 128u) ? -v : v;
}

static double h_fp4(uint32_t c) {
  static const double t[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
  const double v = t[c & 7u];
  return (c & 8u) ? -v : v;
}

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
  double gauss() {
    const double u1 = std::max(1e-12, double(next() >> 11) * 0x1p-53);
    const double u2 = double(next() >> 11) * 0x1p-53;
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.28318530717958647692 * u2);
  }
  uint32_t below(uint32_t n) { return uint32_t(next() % n); }
};

// Exact ue4m3 byte for normal power of two 2^e (e in [-6, 8], bias = 7).
static uint8_t h_pow2_e4m3(int exp_p2) { return static_cast<uint8_t>((exp_p2 + 7) << 3); }

template <typename T>
struct DevBuf {
  T* ptr = nullptr;
  size_t count = 0;
  explicit DevBuf(size_t n = 0) : count(n) {
    if (n > 0) CUDA_OK(cudaMalloc(&ptr, n * sizeof(T)));
  }
  ~DevBuf() {
    if (ptr) cudaFree(ptr);
  }
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;
  void zero() {
    if (ptr && count) CUDA_OK(cudaMemset(ptr, 0, count * sizeof(T)));
  }
  void upload(const std::vector<T>& h) {
    if (!h.empty()) CUDA_OK(cudaMemcpy(ptr, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
  }
  std::vector<T> download() const {
    std::vector<T> h(count);
    if (count) CUDA_OK(cudaMemcpy(h.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
  }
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

struct ErrorStats {
  double max_abs = 0.0;
  double rel_rmse = 0.0;
  double cosine = 1.0;
  int non_finite = 0;
};

static ErrorStats compare_vec(const std::vector<float>& a, const std::vector<float>& b) {
  ErrorStats st;
  double num = 0.0, da = 0.0, db = 0.0, diff2 = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
      ++st.non_finite;
      continue;
    }
    const double av = a[i], bv = b[i];
    const double d = std::abs(av - bv);
    if (d > st.max_abs) st.max_abs = d;
    diff2 += d * d;
    num += av * bv;
    da += av * av;
    db += bv * bv;
  }
  st.rel_rmse = (db > 0.0) ? std::sqrt(diff2 / db) : std::sqrt(diff2);
  st.cosine = (da > 0.0 && db > 0.0) ? (num / (std::sqrt(da) * std::sqrt(db))) : (diff2 == 0.0 ? 1.0 : 0.0);
  return st;
}

static std::vector<float> bf16_to_f32(const std::vector<uint16_t>& v) {
  std::vector<float> o(v.size());
  for (size_t i = 0; i < v.size(); ++i) o[i] = h_bf2f(v[i]);
  return o;
}

// Quantize a host BF16 [N, K] matrix into device NVFP4 via blackfold's online quantizer.
struct Nvfp4DevWeight {
  DevBuf<uint8_t> q;
  DevBuf<uint8_t> s;
  float global_scale = 1.0f;
  Nvfp4DevWeight(const std::vector<uint16_t>& w_bf16, int N, int K) : q(size_t(N) * (K / 2)), s(size_t(N) * (K / 16)) {
    double amax = 0.0;
    for (uint16_t b : w_bf16) amax = std::max(amax, double(std::abs(h_bf2f(b))));
    global_scale = (amax > 0.0) ? float(amax / (448.0 * 6.0)) : 1.0f;
    DevBuf<uint16_t> dw(w_bf16.size());
    dw.upload(w_bf16);
    const int err = launch_quantize_nvfp4_bf16(dw.ptr, q.ptr, s.ptr, global_scale, N, K, nullptr);
    BF_REQUIRE(err == 0, "launch_quantize_nvfp4_bf16 failed: %d", err);
    SYNC_OK();
  }
  Weight as_weight() const {
    Weight w;
    w.format = WeightFormat::NVFP4;
    w.weight = q.ptr;
    w.scale = s.ptr;
    w.global_scale = global_scale;
    return w;
  }
};

// =============================================================================================
// Test 1A: Dynamic 2-level BF16 -> NVFP4 activation quantizer
// =============================================================================================
static void test_quant_bf16_to_nvfp4() {
  std::printf("[Test 1A] launch_quant_bf16_to_nvfp4\n");
  Rng rng(101);
  const int shapes[][2] = {{1, 64}, {7, 128}, {17, 512}, {33, 2048}};
  for (const auto& sh : shapes) {
    const int rows = sh[0], K = sh[1];
    auto hx = rand_bf16(rng, size_t(rows) * K, -3.5, 3.5);
    // Make row 0 all zeros when rows > 1 to test zero-row stability.
    if (rows > 1) std::fill(hx.begin(), hx.begin() + K, uint16_t(0));
    DevBuf<uint16_t> dx(hx.size());
    dx.upload(hx);
    DevBuf<uint32_t> dq(size_t(rows) * (K / 8));
    DevBuf<uint32_t> ds(size_t(rows) * (K / 64));
    DevBuf<float> dsc(rows);

    LAUNCH_OK(launch_quant_bf16_to_nvfp4(dx.ptr, dq.ptr, ds.ptr, dsc.ptr, rows, K, nullptr));
    SYNC_OK();

    auto hq = dq.download();
    auto hs = ds.download();
    auto hsc = dsc.download();

    std::vector<float> recon(size_t(rows) * K);
    bool valid_ue4m3 = true;
    for (int r = 0; r < rows; ++r) {
      for (int k = 0; k < K; ++k) {
        const uint32_t word = hq[size_t(r) * (K / 8) + (k >> 3)];
        const uint32_t nib = (word >> (4 * (k & 7))) & 15u;
        const uint32_t sword = hs[size_t(r) * (K / 64) + (k >> 6)];
        const uint32_t sbyte = (sword >> (8 * ((k >> 4) & 3))) & 0xffu;
        if (sbyte >= 0x7fu) valid_ue4m3 = false;
        recon[size_t(r) * K + k] = float(h_fp4(nib) * h_e4m3(sbyte) * double(hsc[r]));
      }
    }
    BF_REQUIRE(valid_ue4m3, "rows=%d K=%d produced invalid ue4m3 scale byte (>=0x7f)", rows, K);
    if (rows > 1) {
      double zmax = 0.0;
      for (int k = 0; k < K; ++k) zmax = std::max(zmax, double(std::abs(recon[k])));
      BF_REQUIRE(zmax == 0.0, "zero row reconstructed to non-zero %.6g", zmax);
    }
    const auto st = compare_vec(recon, bf16_to_f32(hx));
    BF_REQUIRE(st.non_finite == 0 && st.cosine > 0.992 && st.rel_rmse < 0.13,
               "rows=%d K=%d non_finite=%d cos=%.6f rel_rmse=%.4f", rows, K, st.non_finite, st.cosine, st.rel_rmse);
  }
}

// =============================================================================================
// Test 1B: Dense W4A4 NVFP4 Prefill GEMM (fallback + native SM120a/SM121a mxf4nvf4)
// =============================================================================================
static void test_gemm_nvfp4_mxf4() {
  std::printf("[Test 1B] launch_gemm_nvfp4_mxf4\n");
  Rng rng(202);
  const int cases[][3] = {
      {1, 128, 256},     // fallback (rows < 16)
      {7, 193, 256},     // fallback (non-aligned N)
      {16, 128, 64},     // native minimal K=64
      {17, 136, 192},    // native odd K/64=3 (has_hi=false tail) + mixed vector/scalar epilogue N=136
      {17, 131, 256},    // native non-aligned M and N
      {65, 136, 320},    // native odd K/64=5 + multi-tile non-aligned
      {65, 257, 512},    // native multi-tile non-aligned
      {130, 512, 2048},  // native Qwen4-like hidden=2048
  };
  for (const auto& c : cases) {
    const int M = c[0], N = c[1], K = c[2];
    auto hx = rand_bf16(rng, size_t(M) * K, -1.5, 1.5);
    auto hw = rand_bf16(rng, size_t(N) * K, -0.5, 0.5);
    Nvfp4DevWeight w_dev(hw, N, K);
    const Weight w = w_dev.as_weight();

    DevBuf<uint16_t> dx(hx.size());
    dx.upload(hx);
    DevBuf<uint16_t> dy_mxf4(size_t(M) * N), dy_ref(size_t(M) * N);
    DevBuf<float> dy_f32(size_t(M) * N), dy_ref_f32(size_t(M) * N);
    const size_t ws_bytes = gemm_nvfp4_mxf4_workspace_bytes(M, K);
    DevBuf<uint8_t> ws(std::max<size_t>(ws_bytes, 256));

    LAUNCH_OK(launch_gemm_nvfp4_mxf4(dx.ptr, w, dy_mxf4.ptr, dy_f32.ptr, ws.ptr, M, N, K, nullptr));
    LAUNCH_OK(launch_gemv_nvfp4(dx.ptr, w_dev.q.ptr, w_dev.s.ptr, w.global_scale, dy_ref.ptr, dy_ref_f32.ptr, M, N, K,
                                nullptr));
    SYNC_OK();

    auto out_f32 = dy_f32.download();
    auto out_bf = bf16_to_f32(dy_mxf4.download());
    auto ref_f32 = dy_ref_f32.download();

    const auto st = compare_vec(out_f32, ref_f32);
    const auto st_bf = compare_vec(out_bf, out_f32);
    if (M < 16) {
      BF_REQUIRE(st.non_finite == 0 && st.max_abs < 1e-4, "fallback M=%d N=%d K=%d max_abs=%.6g", M, N, K, st.max_abs);
    } else {
      BF_REQUIRE(st.non_finite == 0 && st.cosine > 0.990 && st.rel_rmse < 0.14,
                 "M=%d N=%d K=%d non_finite=%d cos=%.6f rel_rmse=%.4f max_abs=%.4f", M, N, K, st.non_finite, st.cosine,
                 st.rel_rmse, st.max_abs);
    }
    BF_REQUIRE(st_bf.non_finite == 0 && st_bf.rel_rmse < 0.01, "BF16/F32 consistency M=%d N=%d rel_rmse=%.5f", M, N,
               st_bf.rel_rmse);
  }
}

// =============================================================================================
// Test 1C: Grouped Unique-Expert W4A4 NVFP4 MoE Prefill
// =============================================================================================
static void test_moe_nvfp4_prefill_mxf4() {
  std::printf("[Test 1C] launch_moe_nvfp4_prefill_mxf4\n");
  Rng rng(303);
  const int cases[][5] = {
      {7, 256, 128, 128, 4},    // fallback (rows < 16)
      {19, 256, 128, 128, 4},   // native non-aligned rows, with shared expert
      {32, 192, 128, 64, 4},    // native odd hidden/64=3 (has_hi=false tail in Stage-1)
      {70, 512, 256, 0, 8},     // native multi-tile (>64 slots per hot expert), no shared expert
      {130, 512, 512, 256, 4},  // native Qwen4-like inter=512 + shared expert
      {36, 320, 768, 128, 4},   // native odd hidden/64=5 + inter=768 + shared expert
      {24, 256, 1088, 0, 4},    // native inter=1088 (odd K/64=17 in Stage-2!)
  };
  for (const auto& c : cases) {
    const int rows = c[0], hidden = c[1], inter = c[2], shared_inter = c[3], top_k = c[4];
    const int E = 12;

    auto hx = rand_bf16(rng, size_t(rows) * hidden, -1.0, 1.0);
    std::vector<int32_t> hpicks(size_t(rows) * top_k);
    std::vector<uint16_t> hweights(size_t(rows) * top_k);
    for (int r = 0; r < rows; ++r) {
      double s = 0.0;
      std::vector<double> w(top_k);
      for (int j = 0; j < top_k; ++j) {
        // Skew routing so expert 0 gets > 64 slots in the rows=70/130 tests!
        hpicks[r * top_k + j] = (j == 0) ? 0 : int32_t(rng.below(E));
        w[j] = rng.uni(0.1, 1.0);
        s += w[j];
      }
      if (r == rows - 1 && top_k >= 2) hpicks[r * top_k + top_k - 1] = -1;  // out-of-range expert edge case
      for (int j = 0; j < top_k; ++j) hweights[r * top_k + j] = h_f2bf(float(w[j] / s));
    }

    std::vector<std::unique_ptr<Nvfp4DevWeight>> gw, uw, dw;
    std::vector<const uint8_t*> h_gw(E), h_gs(E), h_uw(E), h_us(E), h_dw(E), h_ds(E);
    std::vector<float> h_ggs(E), h_ugs(E), h_dgs(E);
    for (int e = 0; e < E; ++e) {
      gw.emplace_back(new Nvfp4DevWeight(rand_bf16(rng, size_t(inter) * hidden, -0.4, 0.4), inter, hidden));
      uw.emplace_back(new Nvfp4DevWeight(rand_bf16(rng, size_t(inter) * hidden, -0.4, 0.4), inter, hidden));
      dw.emplace_back(new Nvfp4DevWeight(rand_bf16(rng, size_t(hidden) * inter, -0.4, 0.4), hidden, inter));
      h_gw[e] = gw.back()->q.ptr;
      h_gs[e] = gw.back()->s.ptr;
      h_ggs[e] = gw.back()->global_scale;
      h_uw[e] = uw.back()->q.ptr;
      h_us[e] = uw.back()->s.ptr;
      h_ugs[e] = uw.back()->global_scale;
      h_dw[e] = dw.back()->q.ptr;
      h_ds[e] = dw.back()->s.ptr;
      h_dgs[e] = dw.back()->global_scale;
    }

    DevBuf<const uint8_t*> d_gw(E), d_gs(E), d_uw(E), d_us(E), d_dw(E), d_ds(E);
    DevBuf<float> d_ggs(E), d_ugs(E), d_dgs(E);
    d_gw.upload(h_gw);
    d_gs.upload(h_gs);
    d_ggs.upload(h_ggs);
    d_uw.upload(h_uw);
    d_us.upload(h_us);
    d_ugs.upload(h_ugs);
    d_dw.upload(h_dw);
    d_ds.upload(h_ds);
    d_dgs.upload(h_dgs);

    ExpertTable tb{};
    tb.gate_w = d_gw.ptr;
    tb.gate_s = d_gs.ptr;
    tb.gate_gs = d_ggs.ptr;
    tb.up_w = d_uw.ptr;
    tb.up_s = d_us.ptr;
    tb.up_gs = d_ugs.ptr;
    tb.down_w = d_dw.ptr;
    tb.down_s = d_ds.ptr;
    tb.down_gs = d_dgs.ptr;
    tb.num_experts = E;

    std::unique_ptr<Nvfp4DevWeight> sg_w, su_w, sd_w;
    DevBuf<uint16_t> s_eg_w(shared_inter > 0 ? hidden : 1);
    Weight sh_gate{}, sh_up{}, sh_down{}, sh_eg{};
    if (shared_inter > 0) {
      sg_w.reset(new Nvfp4DevWeight(rand_bf16(rng, size_t(shared_inter) * hidden, -0.4, 0.4), shared_inter, hidden));
      su_w.reset(new Nvfp4DevWeight(rand_bf16(rng, size_t(shared_inter) * hidden, -0.4, 0.4), shared_inter, hidden));
      sd_w.reset(new Nvfp4DevWeight(rand_bf16(rng, size_t(hidden) * shared_inter, -0.4, 0.4), hidden, shared_inter));
      s_eg_w.upload(rand_bf16(rng, hidden, -0.3, 0.3));
      sh_gate = sg_w->as_weight();
      sh_up = su_w->as_weight();
      sh_down = sd_w->as_weight();
      sh_eg.format = WeightFormat::BF16;
      sh_eg.weight = s_eg_w.ptr;
    }

    DevBuf<uint16_t> dx(hx.size()), dwts(hweights.size());
    DevBuf<int32_t> dpicks(hpicks.size());
    dx.upload(hx);
    dwts.upload(hweights);
    dpicks.upload(hpicks);

    DevBuf<uint16_t> dout_mxf4(size_t(rows) * hidden), dout_ref(size_t(rows) * hidden);
    const size_t ws_b = moe_prefill_mxf4_workspace_bytes(rows, hidden, inter, shared_inter, top_k, E);
    DevBuf<uint8_t> ws(std::max<size_t>(ws_b, 256));

    LAUNCH_OK(launch_moe_nvfp4_prefill_mxf4(dx.ptr, dpicks.ptr, dwts.ptr, tb, sh_gate, sh_up, sh_down, sh_eg,
                                            dout_mxf4.ptr, ws.ptr, rows, hidden, inter, shared_inter, top_k, nullptr));
    SYNC_OK();
    LAUNCH_OK(launch_moe_nvfp4_forward(dx.ptr, dpicks.ptr, dwts.ptr, tb, sh_gate, sh_up, sh_down, sh_eg, dout_ref.ptr,
                                       ws.ptr, rows, hidden, inter, shared_inter, top_k, nullptr));
    SYNC_OK();

    const auto st = compare_vec(bf16_to_f32(dout_mxf4.download()), bf16_to_f32(dout_ref.download()));
    if (rows < 16) {
      BF_REQUIRE(st.non_finite == 0 && st.max_abs == 0.0, "MoE fallback rows=%d max_abs=%.6g", rows, st.max_abs);
    } else {
      BF_REQUIRE(st.non_finite == 0 && st.cosine > 0.985 && st.rel_rmse < 0.18,
                 "MoE rows=%d hidden=%d inter=%d sh=%d topk=%d non_finite=%d cos=%.5f rel_rmse=%.4f", rows, hidden,
                 inter, shared_inter, top_k, st.non_finite, st.cosine, st.rel_rmse);

      // Verify launch_moe_nvfp4_prefill_mxf4_prequant matches launch_moe_nvfp4_prefill_mxf4 when SM120+.
      if (mxf4_device_is_sm120()) {
        DevBuf<uint32_t> dxq(size_t(rows) * (hidden / 8)), dxs(size_t(rows) * (hidden / 64));
        DevBuf<float> dxsc(rows);
        DevBuf<uint16_t> dout_pq(size_t(rows) * hidden);
        LAUNCH_OK(launch_quant_bf16_to_nvfp4(dx.ptr, dxq.ptr, dxs.ptr, dxsc.ptr, rows, hidden, nullptr));
        LAUNCH_OK(launch_moe_nvfp4_prefill_mxf4_prequant(
            dxq.ptr, dxs.ptr, dxsc.ptr, shared_inter > 0 ? dx.ptr : nullptr, dpicks.ptr, dwts.ptr, tb, sh_gate, sh_up,
            sh_down, sh_eg, dout_pq.ptr, ws.ptr, rows, hidden, inter, shared_inter, top_k, nullptr));
        SYNC_OK();
        const auto st_pq = compare_vec(bf16_to_f32(dout_pq.download()), bf16_to_f32(dout_mxf4.download()));
        BF_REQUIRE(st_pq.non_finite == 0 && st_pq.cosine > 0.9999 && st_pq.rel_rmse < 2e-3,
                   "MoE prequant parity rows=%d inter=%d sh=%d non_finite=%d cos=%.6f rel_rmse=%.5f", rows, inter,
                   shared_inter, st_pq.non_finite, st_pq.cosine, st_pq.rel_rmse);
      }
    }
  }

  // Small-activation stress test (weights ~ 0.015, SwiGLU intermediates < 0.005):
  // Proves dynamic per-slot intermediate quantization eliminates E4M3 subnormal clipping/zeroing.
  {
    const int rows = 32, hidden = 256, inter = 128, shared_inter = 0, top_k = 4, E = 8;
    auto hx = rand_bf16(rng, size_t(rows) * hidden, -0.2, 0.2);
    std::vector<int32_t> hpicks(size_t(rows) * top_k);
    std::vector<uint16_t> hweights(size_t(rows) * top_k);
    for (int r = 0; r < rows; ++r) {
      double s = 0.0;
      std::vector<double> w(top_k);
      for (int j = 0; j < top_k; ++j) {
        hpicks[r * top_k + j] = int32_t(rng.below(E));
        w[j] = rng.uni(0.1, 1.0);
        s += w[j];
      }
      for (int j = 0; j < top_k; ++j) hweights[r * top_k + j] = h_f2bf(float(w[j] / s));
    }
    std::vector<std::unique_ptr<Nvfp4DevWeight>> gw, uw, dw;
    std::vector<const uint8_t*> h_gw(E), h_gs(E), h_uw(E), h_us(E), h_dw(E), h_ds(E);
    std::vector<float> h_ggs(E), h_ugs(E), h_dgs(E);
    for (int e = 0; e < E; ++e) {
      gw.emplace_back(new Nvfp4DevWeight(rand_bf16(rng, size_t(inter) * hidden, -0.015, 0.015), inter, hidden));
      uw.emplace_back(new Nvfp4DevWeight(rand_bf16(rng, size_t(inter) * hidden, -0.015, 0.015), inter, hidden));
      dw.emplace_back(new Nvfp4DevWeight(rand_bf16(rng, size_t(hidden) * inter, -0.015, 0.015), hidden, inter));
      h_gw[e] = gw.back()->q.ptr;
      h_gs[e] = gw.back()->s.ptr;
      h_ggs[e] = gw.back()->global_scale;
      h_uw[e] = uw.back()->q.ptr;
      h_us[e] = uw.back()->s.ptr;
      h_ugs[e] = uw.back()->global_scale;
      h_dw[e] = dw.back()->q.ptr;
      h_ds[e] = dw.back()->s.ptr;
      h_dgs[e] = dw.back()->global_scale;
    }
    DevBuf<const uint8_t*> d_gw(E), d_gs(E), d_uw(E), d_us(E), d_dw(E), d_ds(E);
    DevBuf<float> d_ggs(E), d_ugs(E), d_dgs(E);
    d_gw.upload(h_gw);
    d_gs.upload(h_gs);
    d_ggs.upload(h_ggs);
    d_uw.upload(h_uw);
    d_us.upload(h_us);
    d_ugs.upload(h_ugs);
    d_dw.upload(h_dw);
    d_ds.upload(h_ds);
    d_dgs.upload(h_dgs);
    ExpertTable tb{};
    tb.gate_w = d_gw.ptr;
    tb.gate_s = d_gs.ptr;
    tb.gate_gs = d_ggs.ptr;
    tb.up_w = d_uw.ptr;
    tb.up_s = d_us.ptr;
    tb.up_gs = d_ugs.ptr;
    tb.down_w = d_dw.ptr;
    tb.down_s = d_ds.ptr;
    tb.down_gs = d_dgs.ptr;
    tb.num_experts = E;
    Weight empty{};
    DevBuf<uint16_t> dx(hx.size()), dwts(hweights.size());
    DevBuf<int32_t> dpicks(hpicks.size());
    dx.upload(hx);
    dwts.upload(hweights);
    dpicks.upload(hpicks);
    DevBuf<uint16_t> dout_mxf4(size_t(rows) * hidden), dout_ref(size_t(rows) * hidden);
    const size_t ws_b = moe_prefill_mxf4_workspace_bytes(rows, hidden, inter, shared_inter, top_k, E);
    DevBuf<uint8_t> ws(std::max<size_t>(ws_b, 256));

    LAUNCH_OK(launch_moe_nvfp4_prefill_mxf4(dx.ptr, dpicks.ptr, dwts.ptr, tb, empty, empty, empty, empty,
                                            dout_mxf4.ptr, ws.ptr, rows, hidden, inter, shared_inter, top_k, nullptr));
    SYNC_OK();
    LAUNCH_OK(launch_moe_nvfp4_forward(dx.ptr, dpicks.ptr, dwts.ptr, tb, empty, empty, empty, empty, dout_ref.ptr,
                                       ws.ptr, rows, hidden, inter, shared_inter, top_k, nullptr));
    SYNC_OK();

    auto out_f = bf16_to_f32(dout_mxf4.download());
    auto ref_f = bf16_to_f32(dout_ref.download());
    double ref_max = 0.0, out_max = 0.0;
    for (float v : ref_f) ref_max = std::max(ref_max, double(std::abs(v)));
    for (float v : out_f) out_max = std::max(out_max, double(std::abs(v)));
    const auto st = compare_vec(out_f, ref_f);
    std::printf("  [MoE small-act] ref_max=%.3e out_max=%.3e cos=%.5f rel_rmse=%.4f\n", ref_max, out_max, st.cosine,
                st.rel_rmse);
    BF_REQUIRE(ref_max > 0.0 && out_max > 0.0 && st.non_finite == 0 && st.cosine > 0.980 && st.rel_rmse < 0.20,
               "MoE small-activation stress failed: ref_max=%.3e out_max=%.3e non_finite=%d cos=%.5f rel_rmse=%.4f",
               ref_max, out_max, st.non_finite, st.cosine, st.rel_rmse);

    // Also test prequant launcher on the small-activation stress test (x_bf16 == nullptr when no shared expert).
    if (mxf4_device_is_sm120()) {
      DevBuf<uint32_t> dxq(size_t(rows) * (hidden / 8)), dxs(size_t(rows) * (hidden / 64));
      DevBuf<float> dxsc(rows);
      DevBuf<uint16_t> dout_pq(size_t(rows) * hidden);
      LAUNCH_OK(launch_quant_bf16_to_nvfp4(dx.ptr, dxq.ptr, dxs.ptr, dxsc.ptr, rows, hidden, nullptr));
      LAUNCH_OK(launch_moe_nvfp4_prefill_mxf4_prequant(dxq.ptr, dxs.ptr, dxsc.ptr, nullptr, dpicks.ptr, dwts.ptr, tb,
                                                       empty, empty, empty, empty, dout_pq.ptr, ws.ptr, rows, hidden,
                                                       inter, shared_inter, top_k, nullptr));
      SYNC_OK();
      const auto st_pq = compare_vec(bf16_to_f32(dout_pq.download()), ref_f);
      BF_REQUIRE(st_pq.non_finite == 0 && st_pq.cosine > 0.980 && st_pq.rel_rmse < 0.20,
                 "MoE prequant small-activation failed: cos=%.5f rel_rmse=%.4f", st_pq.cosine, st_pq.rel_rmse);
    }
  }
}

// =============================================================================================
// Test 1D: Exact One-Hot Power-of-Two Scale & Single-Nibble SM120a/SM121a Hardware Probe (P0-1)
// =============================================================================================
static void test_mxf4_scale_and_nibble_probe(int cc_major) {
  std::printf("[Test 1D] SM120 mxf4nvf4 exact power-of-two scale & single-nibble probe\n");
  const bool is_sm120 = mxf4_device_is_sm120();
  BF_REQUIRE(is_sm120 == (cc_major >= 12), "mxf4_device_is_sm120()=%d disagrees with cc_major=%d", int(is_sm120),
             cc_major);
  if (!is_sm120) {
    std::printf("  (pre-SM120 device: verifying launch_gemm_nvfp4_mxf4_prequant rejects cleanly)\n");
    DevBuf<uint32_t> xq(16 * 8), xs(16 * 1);
    DevBuf<float> xsc(16), yf(16 * 16);
    DevBuf<uint8_t> wq(16 * 32), ws(16 * 4);
    Weight w{};
    w.format = WeightFormat::NVFP4;
    w.weight = wq.ptr;
    w.scale = ws.ptr;
    w.global_scale = 1.0f;
    const int rc = launch_gemm_nvfp4_mxf4_prequant(xq.ptr, xs.ptr, xsc.ptr, w, nullptr, yf.ptr, 16, 16, 64, nullptr);
    BF_REQUIRE(rc == static_cast<int>(cudaErrorNotSupported), "expected cudaErrorNotSupported, got %d", rc);
    return;
  }

  // 1D-1: Dense distinct power-of-two E4M3 scales on M=16,N=16,K=64 and M=64,N=128,K=128.
  // Every nibble in A (W) and B (X) is 0x2 (exact 1.0). Every D[m][n] must match
  // sum_{j=0}^{K/16-1} 16 * sa[n][j] * sb[m][j] to EXACT 0.0f error.
  const int shapes[][3] = {{16, 16, 64}, {64, 128, 128}};
  for (const auto& sh : shapes) {
    const int M = sh[0], N = sh[1], K = sh[2];
    const int nblk = K / 16;
    const int n64 = K / 64;
    std::vector<uint8_t> h_wq(size_t(N) * (K / 2), 0x22u);      // every nibble = 0x2 (+1.0)
    std::vector<uint32_t> h_xq(size_t(M) * (K / 8), 0x22222222u);
    std::vector<uint8_t> h_ws(size_t(N) * nblk, 0u);
    std::vector<uint32_t> h_xs(size_t(M) * n64, 0u);
    std::vector<float> h_xsc(M, 1.0f);
    std::vector<double> sa_val(size_t(N) * nblk), sb_val(size_t(M) * nblk);

    for (int n = 0; n < N; ++n) {
      for (int j = 0; j < nblk; ++j) {
        // Distinct power-of-two in {0.25, 0.5, 1, 2, 4, 8, 16} with row-half asymmetry (n<8 vs n>=8).
        const int exp_p2 = ((n * 3 + j * 5 + ((n & 8) ? 2 : 0)) % 7) - 2;
        const uint8_t b = h_pow2_e4m3(exp_p2);
        h_ws[size_t(n) * nblk + j] = b;
        sa_val[size_t(n) * nblk + j] = h_e4m3(b);
      }
    }
    for (int m = 0; m < M; ++m) {
      for (int j = 0; j < nblk; ++j) {
        const int exp_p2 = ((m * 5 + j * 3 + ((m & 8) ? 1 : 0)) % 7) - 2;
        const uint8_t b = h_pow2_e4m3(exp_p2);
        h_xs[size_t(m) * n64 + (j >> 2)] |= (uint32_t(b) << (8 * (j & 3)));
        sb_val[size_t(m) * nblk + j] = h_e4m3(b);
      }
    }

    DevBuf<uint8_t> d_wq(h_wq.size()), d_ws(h_ws.size());
    DevBuf<uint32_t> d_xq(h_xq.size()), d_xs(h_xs.size());
    DevBuf<float> d_xsc(M), d_yf(size_t(M) * N);
    d_wq.upload(h_wq);
    d_ws.upload(h_ws);
    d_xq.upload(h_xq);
    d_xs.upload(h_xs);
    d_xsc.upload(h_xsc);
    Weight w{};
    w.format = WeightFormat::NVFP4;
    w.weight = d_wq.ptr;
    w.scale = d_ws.ptr;
    w.global_scale = 1.0f;

    LAUNCH_OK(launch_gemm_nvfp4_mxf4_prequant(d_xq.ptr, d_xs.ptr, d_xsc.ptr, w, nullptr, d_yf.ptr, M, N, K, nullptr));
    SYNC_OK();
    auto got = d_yf.download();

    int mismatches = 0;
    double max_err = 0.0;
    for (int m = 0; m < M; ++m) {
      for (int n = 0; n < N; ++n) {
        double expected = 0.0;
        for (int j = 0; j < nblk; ++j) expected += 16.0 * sa_val[size_t(n) * nblk + j] * sb_val[size_t(m) * nblk + j];
        const double err = std::abs(double(got[size_t(m) * N + n]) - expected);
        if (err != 0.0) {
          ++mismatches;
          max_err = std::max(max_err, err);
        }
      }
    }
    BF_REQUIRE(mismatches == 0, "1D-1 dense power-of-two scale probe M=%d N=%d K=%d: %d mismatches (max_err=%.6g)", M,
               N, K, mismatches, max_err);
  }

  // 1D-2: Exhaustive one-hot scale probe across ALL 16x4 A scale slots and matching B scale slots.
  {
    const int M = 16, N = 16, K = 64;
    std::vector<uint8_t> h_wq(size_t(N) * (K / 2), 0x22u);
    std::vector<uint32_t> h_xq(size_t(M) * (K / 8), 0x22222222u);
    std::vector<float> h_xsc(M, 1.0f);
    DevBuf<uint8_t> d_wq(h_wq.size()), d_ws(size_t(N) * 4);
    DevBuf<uint32_t> d_xq(h_xq.size()), d_xs(M);
    DevBuf<float> d_xsc(M), d_yf(size_t(M) * N);
    d_wq.upload(h_wq);
    d_xq.upload(h_xq);
    d_xsc.upload(h_xsc);
    Weight w{};
    w.format = WeightFormat::NVFP4;
    w.weight = d_wq.ptr;
    w.scale = d_ws.ptr;
    w.global_scale = 1.0f;

    int oh_mismatches = 0;
    for (int n0 = 0; n0 < 16; ++n0) {
      for (int j0 = 0; j0 < 4; ++j0) {
        const int m0 = (n0 * 5 + 3) % 16;
        std::vector<uint8_t> h_ws(size_t(N) * 4, 0u);
        std::vector<uint32_t> h_xs(M, 0u);
        h_ws[size_t(n0) * 4 + j0] = h_pow2_e4m3(1);  // sa = 2.0
        h_xs[m0] = uint32_t(h_pow2_e4m3(2)) << (8 * j0);  // sb = 4.0
        d_ws.upload(h_ws);
        d_xs.upload(h_xs);
        LAUNCH_OK(
            launch_gemm_nvfp4_mxf4_prequant(d_xq.ptr, d_xs.ptr, d_xsc.ptr, w, nullptr, d_yf.ptr, M, N, K, nullptr));
        SYNC_OK();
        auto got = d_yf.download();
        for (int m = 0; m < M; ++m) {
          for (int n = 0; n < N; ++n) {
            const float exp_v = (m == m0 && n == n0) ? 128.0f : 0.0f;
            if (got[size_t(m) * N + n] != exp_v) ++oh_mismatches;
          }
        }
      }
    }
    BF_REQUIRE(oh_mismatches == 0, "1D-2 one-hot 16x4 scale probe had %d mismatches", oh_mismatches);
  }

  // 1D-3: Single-nonzero-nibble probe (pins A/B low/high nibble order, K-halves, and sign bits).
  {
    const int M = 16, N = 16, K = 64;
    const uint8_t one_sc = h_pow2_e4m3(0);  // 1.0
    const uint32_t one_sc4 = uint32_t(one_sc) * 0x01010101u;
    std::vector<uint8_t> h_ws(size_t(N) * 4, one_sc);
    std::vector<uint32_t> h_xs(M, one_sc4);
    std::vector<float> h_xsc(M, 1.0f);
    DevBuf<uint8_t> d_wq(size_t(N) * (K / 2)), d_ws(h_ws.size());
    DevBuf<uint32_t> d_xq(size_t(M) * (K / 8)), d_xs(M);
    DevBuf<float> d_xsc(M), d_yf(size_t(M) * N);
    d_ws.upload(h_ws);
    d_xs.upload(h_xs);
    d_xsc.upload(h_xsc);
    Weight w{};
    w.format = WeightFormat::NVFP4;
    w.weight = d_wq.ptr;
    w.scale = d_ws.ptr;
    w.global_scale = 1.0f;

    const int ks[] = {0, 1, 7, 8, 15, 16, 31, 32, 33, 47, 48, 63};
    int nib_mismatches = 0;
    for (int idx = 0; idx < int(sizeof(ks) / sizeof(ks[0])); ++idx) {
      const int k = ks[idx];
      const int n0 = (idx * 3 + 1) % 16;  // covers both n0 < 8 and n0 >= 8
      const int m0 = (idx * 5 + 2) % 16;

      // (a) Matched k: W[n0, k] = +1.0 (0x2), X[m0, k] = +1.0 (0x2) -> D[m0][n0] == 1.0 exact.
      std::vector<uint8_t> h_wq(size_t(N) * (K / 2), 0u);
      std::vector<uint32_t> h_xq(size_t(M) * (K / 8), 0u);
      h_wq[size_t(n0) * (K / 2) + (k >> 1)] = uint8_t(0x2u << (4 * (k & 1)));
      h_xq[size_t(m0) * (K / 8) + (k >> 3)] = uint32_t(0x2u) << (4 * (k & 7));
      d_wq.upload(h_wq);
      d_xq.upload(h_xq);
      LAUNCH_OK(launch_gemm_nvfp4_mxf4_prequant(d_xq.ptr, d_xs.ptr, d_xsc.ptr, w, nullptr, d_yf.ptr, M, N, K, nullptr));
      SYNC_OK();
      auto got = d_yf.download();
      for (int m = 0; m < M; ++m)
        for (int n = 0; n < N; ++n)
          if (got[size_t(m) * N + n] != ((m == m0 && n == n0) ? 1.0f : 0.0f)) ++nib_mismatches;

      // (b) Mismatched low/high nibble k^1: must produce exact 0.0 everywhere.
      const int km = k ^ 1;
      std::fill(h_xq.begin(), h_xq.end(), 0u);
      h_xq[size_t(m0) * (K / 8) + (km >> 3)] = uint32_t(0x2u) << (4 * (km & 7));
      d_xq.upload(h_xq);
      LAUNCH_OK(launch_gemm_nvfp4_mxf4_prequant(d_xq.ptr, d_xs.ptr, d_xsc.ptr, w, nullptr, d_yf.ptr, M, N, K, nullptr));
      SYNC_OK();
      got = d_yf.download();
      for (float v : got)
        if (v != 0.0f) ++nib_mismatches;

      // (c) Signed magnitude: W[n0, k] = -1.0 (0xa), X[m0, k] = +2.0 (0x4) -> D[m0][n0] == -2.0 exact.
      std::fill(h_wq.begin(), h_wq.end(), 0u);
      std::fill(h_xq.begin(), h_xq.end(), 0u);
      h_wq[size_t(n0) * (K / 2) + (k >> 1)] = uint8_t(0xau << (4 * (k & 1)));
      h_xq[size_t(m0) * (K / 8) + (k >> 3)] = uint32_t(0x4u) << (4 * (k & 7));
      d_wq.upload(h_wq);
      d_xq.upload(h_xq);
      LAUNCH_OK(launch_gemm_nvfp4_mxf4_prequant(d_xq.ptr, d_xs.ptr, d_xsc.ptr, w, nullptr, d_yf.ptr, M, N, K, nullptr));
      SYNC_OK();
      got = d_yf.download();
      for (int m = 0; m < M; ++m)
        for (int n = 0; n < N; ++n)
          if (got[size_t(m) * N + n] != ((m == m0 && n == n0) ? -2.0f : 0.0f)) ++nib_mismatches;
    }
    BF_REQUIRE(nib_mismatches == 0, "1D-3 single-nonzero-nibble probe had %d mismatches", nib_mismatches);
  }
}

// =============================================================================================
// Test 2: Tensor-Core Chunk-64 WY GDN Prefill (including >512 macro-wave boundary!)
// =============================================================================================
static void test_gdn_prefill_tc() {
  std::printf("[Test 2] launch_gdn_prefill_tc\n");
  Rng rng(404);
  const int cases[][5] = {
      {1, 2, 4, 1, 0},     // single row, sigmoid gate
      {17, 2, 4, 0, 0},    // non-chunk-aligned, SiLU gate
      {64, 2, 4, 1, 0},    // exact 1 chunk
      {130, 2, 4, 1, 0},   // multi-chunk + partial tail
      {577, 2, 4, 1, 0},   // > 512 tokens: exercises multi-wave macro-batching!
      {1024, 2, 4, 1, 1},  // slow-decay stress test: a_log = -6.0f across 16 chunks / 2 macro-waves!
  };
  constexpr int DK = 128, DV = 128, TAPS = 4;
  for (const auto& c : cases) {
    const int rows = c[0], NK = c[1], NV = c[2], gate_sig = c[3], slow_decay = c[4];
    const int C = 2 * NK * DK + NV * DV;
    const int flags = (rows == 17) ? (1 | 2 | 4 | 8) : 0;  // exercise both BF16 & FP32 conv/norm weights

    auto h_qkv = rand_bf16(rng, size_t(rows) * C, -1.0, 1.0);
    auto h_z = rand_bf16(rng, size_t(rows) * NV * DV, -1.0, 1.0);
    auto h_b = rand_bf16(rng, size_t(rows) * NV, -1.0, 1.0);
    auto h_a = rand_bf16(rng, size_t(rows) * NV, -2.0, 0.5);
    auto h_tail = rand_bf16(rng, size_t(TAPS - 1) * C, -0.5, 0.5);
    auto h_alog = slow_decay ? std::vector<float>(NV, -6.0f) : rand_f32(rng, NV, -2.5, -0.5);
    auto h_dt = rand_f32(rng, NV, -1.0, 1.0);
    auto h_state = rand_f32(rng, size_t(NV) * DV * DK, -0.2, 0.2);

    DevBuf<uint16_t> d_qkv(h_qkv.size()), d_z(h_z.size()), d_b(h_b.size()), d_a(h_a.size());
    d_qkv.upload(h_qkv);
    d_z.upload(h_z);
    d_b.upload(h_b);
    d_a.upload(h_a);

    DevBuf<uint16_t> d_cw_bf(size_t(C) * TAPS), d_nw_bf(DV);
    DevBuf<float> d_cw_f(size_t(C) * TAPS), d_nw_f(DV);
    d_cw_bf.upload(rand_bf16(rng, size_t(C) * TAPS, -0.3, 0.3));
    d_nw_bf.upload(rand_bf16(rng, DV, 0.5, 1.5));
    d_cw_f.upload(rand_f32(rng, size_t(C) * TAPS, -0.3, 0.3));
    d_nw_f.upload(rand_f32(rng, DV, 0.5, 1.5));
    const void* cw_ptr = (flags & 1) ? static_cast<const void*>(d_cw_f.ptr) : static_cast<const void*>(d_cw_bf.ptr);
    const void* nw_ptr = (flags & 2) ? static_cast<const void*>(d_nw_f.ptr) : static_cast<const void*>(d_nw_bf.ptr);

    DevBuf<float> d_alog(NV), d_dt(NV);
    d_alog.upload(h_alog);
    d_dt.upload(h_dt);

    DevBuf<uint16_t> d_tail_tc(h_tail.size()), d_tail_ref(h_tail.size());
    d_tail_tc.upload(h_tail);
    d_tail_ref.upload(h_tail);
    DevBuf<float> d_st_tc(h_state.size()), d_st_ref(h_state.size());
    d_st_tc.upload(h_state);
    d_st_ref.upload(h_state);
    DevBuf<uint16_t> d_out_tc(size_t(rows) * NV * DV), d_out_ref(size_t(rows) * NV * DV);

    const size_t ws_b = gdn_prefill_tc_workspace_bytes(rows, NK, NV);
    DevBuf<uint8_t> ws(std::max<size_t>(ws_b, 256));

    LAUNCH_OK(launch_gdn_prefill_tc(d_qkv.ptr, d_z.ptr, d_b.ptr, d_a.ptr, d_tail_tc.ptr, cw_ptr, d_alog.ptr, d_dt.ptr,
                                    nw_ptr, 1e-6f, d_st_tc.ptr, d_out_tc.ptr, ws.ptr, rows, NK, NV, gate_sig, flags,
                                    nullptr));
    LAUNCH_OK(launch_gdn_step(d_qkv.ptr, d_z.ptr, d_b.ptr, d_a.ptr, d_tail_ref.ptr, cw_ptr, d_alog.ptr, d_dt.ptr,
                              nw_ptr, 1e-6f, d_st_ref.ptr, nullptr, d_out_ref.ptr, rows, NK, NV, gate_sig, flags,
                              nullptr));
    SYNC_OK();

    auto tail_tc = d_tail_tc.download(), tail_ref = d_tail_ref.download();
    BF_REQUIRE(tail_tc == tail_ref, "GDN conv_tail mismatch at rows=%d", rows);

    const auto st_o = compare_vec(bf16_to_f32(d_out_tc.download()), bf16_to_f32(d_out_ref.download()));
    const auto st_s = compare_vec(d_st_tc.download(), d_st_ref.download());
    if (slow_decay) {
      std::printf("  [GDN slow-decay a_log=-6 rows=%d] out_cos=%.6f state_cos=%.6f\n", rows, st_o.cosine, st_s.cosine);
      BF_REQUIRE(st_o.non_finite == 0 && st_o.cosine > 0.999,
                 "GDN slow-decay out rows=%d non_finite=%d cos=%.6f max_abs=%.5f", rows, st_o.non_finite, st_o.cosine,
                 st_o.max_abs);
      BF_REQUIRE(st_s.non_finite == 0 && st_s.cosine > 0.999,
                 "GDN slow-decay state rows=%d non_finite=%d cos=%.6f max_abs=%.5f", rows, st_s.non_finite,
                 st_s.cosine, st_s.max_abs);
    } else {
      BF_REQUIRE(st_o.non_finite == 0 && st_o.cosine > 0.9995 && st_o.max_abs < 0.05,
                 "GDN out rows=%d non_finite=%d cos=%.6f max_abs=%.5f rel_rmse=%.5f", rows, st_o.non_finite,
                 st_o.cosine, st_o.max_abs, st_o.rel_rmse);
      BF_REQUIRE(st_s.non_finite == 0 && st_s.cosine > 0.9995 && st_s.max_abs < 0.05,
                 "GDN state rows=%d non_finite=%d cos=%.6f max_abs=%.5f rel_rmse=%.5f", rows, st_s.non_finite,
                 st_s.cosine, st_s.max_abs, st_s.rel_rmse);
    }
  }
}

// =============================================================================================
// Test 3: Fast 2-Pass Sign-Sketch lm_head (formats, stride/pad, BF16 tie parity, real recall)
// =============================================================================================
static void test_lm_head_2pass() {
  std::printf("[Test 3] launch_quantize_lm_1bit + launch_lm_head_2pass\n");
  Rng rng(505);

  // 3A. Multi-format + hidden>2048 + rows>1 exactness on returned candidates.
  struct Case {
    int rows, vocab, hidden, top_cands, out_top_m;
    WeightFormat fmt;
  };
  const Case cases[] = {
      {1, 4096, 512, 512, 32, WeightFormat::BF16},
      {5, 4096, 1024, 512, 32, WeightFormat::W8A16},
      {1, 4096, 2048, 512, 32, WeightFormat::NVFP4},
      {8, 2048, 2560, 512, 32, WeightFormat::BF16},  // hidden > 2048 (multi-chunk LUT) + rows=8 (batched 4-row LUT)
      {3, 16, 256, 64, 32, WeightFormat::BF16},      // vocab < out_top_m: verifies stride==out_top_m & (-1, -inf) pad!
  };
  for (const auto& c : cases) {
    auto hw = rand_bf16(rng, size_t(c.vocab) * c.hidden, -0.3, 0.3);
    auto hx = rand_bf16(rng, size_t(c.rows) * c.hidden, -1.0, 1.0);

    DevBuf<uint16_t> dw_bf(hw.size());
    dw_bf.upload(hw);
    DevBuf<int8_t> dw_i8(c.fmt == WeightFormat::W8A16 ? hw.size() : 1);
    DevBuf<float> drs(c.fmt == WeightFormat::W8A16 ? c.vocab : 1);
    std::unique_ptr<Nvfp4DevWeight> nv;
    Weight w{};
    if (c.fmt == WeightFormat::BF16) {
      w.format = WeightFormat::BF16;
      w.weight = dw_bf.ptr;
    } else if (c.fmt == WeightFormat::W8A16) {
      LAUNCH_OK(launch_quantize_w8a16(dw_bf.ptr, dw_i8.ptr, drs.ptr, c.vocab, c.hidden, nullptr));
      SYNC_OK();
      w.format = WeightFormat::W8A16;
      w.weight = dw_i8.ptr;
      w.row_scale = drs.ptr;
    } else {
      nv.reset(new Nvfp4DevWeight(hw, c.vocab, c.hidden));
      w = nv->as_weight();
    }

    DevBuf<uint32_t> d_bits(size_t(c.vocab) * (c.hidden / 32));
    DevBuf<float> d_norms(c.vocab);
    LmHeadSignSketch sk{};
    sk.bits = d_bits.ptr;
    sk.row_norms = d_norms.ptr;
    LAUNCH_OK(launch_quantize_lm_1bit(w, sk, c.vocab, c.hidden, nullptr));

    DevBuf<uint16_t> dx(hx.size());
    dx.upload(hx);
    const int valid_m = std::min(c.out_top_m, std::min(c.top_cands, c.vocab));
    DevBuf<int32_t> d_top_ids(size_t(c.rows) * c.out_top_m), d_argmax(c.rows);
    DevBuf<float> d_top_lg(size_t(c.rows) * c.out_top_m);
    const size_t ws_b = lm_head_2pass_workspace_bytes(c.rows, c.vocab, c.top_cands);
    DevBuf<uint8_t> ws(std::max<size_t>(ws_b, 256));

    LAUNCH_OK(launch_lm_head_2pass(dx.ptr, w, sk, d_top_ids.ptr, d_top_lg.ptr, d_argmax.ptr, ws.ptr, c.rows, c.vocab,
                                   c.hidden, c.top_cands, nullptr, c.out_top_m));

    DevBuf<uint16_t> d_ref_bf(size_t(c.rows) * c.vocab);
    DevBuf<float> d_ref_f32(size_t(c.rows) * c.vocab);
    DevBuf<int32_t> d_ref_argmax(c.rows);
    LAUNCH_OK(launch_gemv(w, dx.ptr, d_ref_bf.ptr, d_ref_f32.ptr, c.rows, c.vocab, c.hidden, nullptr));
    LAUNCH_OK(launch_argmax_bf16(d_ref_bf.ptr, d_ref_argmax.ptr, c.rows, c.vocab, nullptr));
    SYNC_OK();

    auto top_ids = d_top_ids.download();
    auto top_lg = d_top_lg.download();
    auto argmax = d_argmax.download();
    auto ref_f32 = d_ref_f32.download();
    auto ref_arg = d_ref_argmax.download();

    for (int r = 0; r < c.rows; ++r) {
      if (c.vocab <= c.top_cands) {
        BF_REQUIRE(argmax[r] == ref_arg[r], "exact-all-cands argmax=%d ref=%d", argmax[r], ref_arg[r]);
      }
      for (int m = 0; m < valid_m; ++m) {
        const int id = top_ids[r * c.out_top_m + m];
        const float lg = top_lg[r * c.out_top_m + m];
        BF_REQUIRE(id >= 0 && id < c.vocab, "invalid candidate id=%d at r=%d m=%d", id, r, m);
        if (id >= 0 && id < c.vocab) {
          const float ref_v = ref_f32[size_t(r) * c.vocab + id];
          BF_REQUIRE(std::abs(lg - ref_v) < 1e-3f, "exact logit mismatch id=%d got=%.6f ref=%.6f", id, lg, ref_v);
        }
        if (m > 0) {
          BF_REQUIRE(top_lg[r * c.out_top_m + m - 1] >= lg, "top logits not sorted descending at m=%d", m);
        }
      }
      // Verify tail padding uses stride == out_top_m with (-1, -INFINITY).
      for (int m = valid_m; m < c.out_top_m; ++m) {
        const int id = top_ids[r * c.out_top_m + m];
        const float lg = top_lg[r * c.out_top_m + m];
        BF_REQUIRE(id == -1 && std::isinf(lg) && lg < 0.0f, "tail pad mismatch at r=%d m=%d: id=%d lg=%g", r, m, id,
                   lg);
      }
    }
  }

  // 3B. BF16 tie-break parity against launch_argmax_bf16 (FP32 20.03f at id=50 vs 20.00f at id=10
  //     both round to BF16 20.0f -> launch_argmax_bf16 picks lowest id=10).
  {
    const int vocab = 128, hidden = 64;
    std::vector<uint16_t> hw(size_t(vocab) * hidden, 0u);
    std::vector<uint16_t> hx(hidden, 0u);
    hx[0] = h_f2bf(1.0f);
    hx[1] = h_f2bf(1.0f);
    // id=10 -> dot = 20.00f; id=50 -> dot = 20.0f + 0.03125f = 20.03125f (rounds to BF16 20.0f!).
    hw[size_t(10) * hidden + 0] = h_f2bf(20.0f);
    hw[size_t(50) * hidden + 0] = h_f2bf(20.0f);
    hw[size_t(50) * hidden + 1] = h_f2bf(0.03125f);
    DevBuf<uint16_t> dw(hw.size()), dx(hx.size());
    dw.upload(hw);
    dx.upload(hx);
    Weight w{};
    w.format = WeightFormat::BF16;
    w.weight = dw.ptr;
    DevBuf<uint32_t> d_bits(size_t(vocab) * (hidden / 32));
    DevBuf<float> d_norms(vocab);
    LmHeadSignSketch sk{d_bits.ptr, d_norms.ptr, 0, 0};
    LAUNCH_OK(launch_quantize_lm_1bit(w, sk, vocab, hidden, nullptr));
    DevBuf<int32_t> d_top_ids(32), d_argmax(1), d_ref_arg(1);
    DevBuf<float> d_top_lg(32), d_ref_f32(vocab);
    DevBuf<uint16_t> d_ref_bf(vocab);
    DevBuf<uint8_t> ws(lm_head_2pass_workspace_bytes(1, vocab, vocab));
    LAUNCH_OK(
        launch_lm_head_2pass(dx.ptr, w, sk, d_top_ids.ptr, d_top_lg.ptr, d_argmax.ptr, ws.ptr, 1, vocab, hidden, vocab,
                             nullptr, 32));
    LAUNCH_OK(launch_gemv(w, dx.ptr, d_ref_bf.ptr, d_ref_f32.ptr, 1, vocab, hidden, nullptr));
    LAUNCH_OK(launch_argmax_bf16(d_ref_bf.ptr, d_ref_arg.ptr, 1, vocab, nullptr));
    SYNC_OK();
    auto a2 = d_argmax.download();
    auto ar = d_ref_arg.download();
    auto tids = d_top_ids.download();
    BF_REQUIRE(ar[0] == 10 && a2[0] == ar[0] && tids[0] == 50,
               "BF16 tie parity failed: 2pass_argmax=%d ref_argmax=%d fp32_top0=%d (expected 10, 10, 50)", a2[0], ar[0],
               tids[0]);
  }

  // 3C. Honest non-rigged random-Gaussian + realistic peaked recall test (top_cands=512, out_top_m=32).
  for (int peaked = 0; peaked < 2; ++peaked) {
    const int rows = 16, vocab = 8192, hidden = 2048, top_cands = 512, out_top_m = 32;
    const double inv_sqrt_h = 1.0 / std::sqrt(double(hidden));
    std::vector<uint16_t> hw(size_t(vocab) * hidden);
    for (auto& v : hw) v = h_f2bf(float(rng.gauss() * inv_sqrt_h));
    std::vector<uint16_t> hx(size_t(rows) * hidden);
    for (auto& v : hx) v = h_f2bf(float(rng.gauss()));
    if (peaked) {
      // Add realistic LLM-like peaked signal (~4..7 sigma) to 32 random vocab tokens per row
      // (mixed with Gaussian noise, NOT copying x directly).
      for (int r = 0; r < rows; ++r) {
        double xnorm2 = 0.0;
        for (int d = 0; d < hidden; ++d) {
          const double xv = h_bf2f(hx[size_t(r) * hidden + d]);
          xnorm2 += xv * xv;
        }
        const double inv_xn2 = 1.0 / std::max(xnorm2, 1e-6);
        for (int k = 0; k < 32; ++k) {
          const int tok = int(rng.below(vocab));
          const double target_z = 3.5 + 3.0 * (double(31 - k) / 31.0);  // 3.5σ .. 6.5σ
          const double alpha = target_z * inv_xn2;
          for (int d = 0; d < hidden; ++d) {
            const double wv = h_bf2f(hw[size_t(tok) * hidden + d]) + alpha * h_bf2f(hx[size_t(r) * hidden + d]);
            hw[size_t(tok) * hidden + d] = h_f2bf(float(wv));
          }
        }
      }
    }

    DevBuf<uint16_t> dw(hw.size()), dx(hx.size());
    dw.upload(hw);
    dx.upload(hx);
    Weight w{};
    w.format = WeightFormat::BF16;
    w.weight = dw.ptr;
    DevBuf<uint32_t> d_bits(size_t(vocab) * (hidden / 32));
    DevBuf<float> d_norms(vocab);
    LmHeadSignSketch sk{d_bits.ptr, d_norms.ptr, 0, 0};
    LAUNCH_OK(launch_quantize_lm_1bit(w, sk, vocab, hidden, nullptr));

    DevBuf<int32_t> d_top_ids(size_t(rows) * out_top_m), d_argmax(rows), d_ref_arg(rows);
    DevBuf<float> d_top_lg(size_t(rows) * out_top_m), d_ref_f32(size_t(rows) * vocab);
    DevBuf<uint16_t> d_ref_bf(size_t(rows) * vocab);
    DevBuf<uint8_t> ws(lm_head_2pass_workspace_bytes(rows, vocab, top_cands));

    LAUNCH_OK(launch_lm_head_2pass(dx.ptr, w, sk, d_top_ids.ptr, d_top_lg.ptr, d_argmax.ptr, ws.ptr, rows, vocab,
                                   hidden, top_cands, nullptr, out_top_m));
    LAUNCH_OK(launch_gemv(w, dx.ptr, d_ref_bf.ptr, d_ref_f32.ptr, rows, vocab, hidden, nullptr));
    LAUNCH_OK(launch_argmax_bf16(d_ref_bf.ptr, d_ref_arg.ptr, rows, vocab, nullptr));
    SYNC_OK();

    auto top_ids = d_top_ids.download();
    auto argmax = d_argmax.download();
    auto ref_f32 = d_ref_f32.download();
    auto ref_arg = d_ref_arg.download();

    int hits1 = 0, hits32 = 0;
    for (int r = 0; r < rows; ++r) {
      if (argmax[r] == ref_arg[r]) ++hits1;
      std::vector<int> idx(vocab);
      std::iota(idx.begin(), idx.end(), 0);
      const float* row_ref = ref_f32.data() + size_t(r) * vocab;
      std::partial_sort(idx.begin(), idx.begin() + out_top_m, idx.end(), [&](int a, int b) {
        if (row_ref[a] != row_ref[b]) return row_ref[a] > row_ref[b];
        return a < b;
      });
      for (int m = 0; m < out_top_m; ++m) {
        const int cand = top_ids[r * out_top_m + m];
        for (int j = 0; j < out_top_m; ++j) {
          if (idx[j] == cand) {
            ++hits32;
            break;
          }
        }
      }
    }
    const double r1 = double(hits1) / double(rows);
    const double r32 = double(hits32) / double(rows * out_top_m);
    std::printf("  [lm_head_2pass %s V=%d H=%d K=%d M=%d] recall@1=%.3f recall@32=%.3f\n",
                peaked ? "peaked-Gaussian" : "pure-Gaussian", vocab, hidden, top_cands, out_top_m, r1, r32);
    if (peaked) {
      BF_REQUIRE(r1 >= 0.90 && r32 >= 0.90, "peaked-Gaussian recall too low: r@1=%.3f r@32=%.3f", r1, r32);
    } else {
      BF_REQUIRE(r1 >= 0.80 && r32 >= 0.70, "pure-Gaussian recall too low: r@1=%.3f r@32=%.3f", r1, r32);
    }
  }
}

// =============================================================================================
// Test 4: Exact 0-TV Sampled Speculative Verification (T=0 greedy parity + T>0 0-TV check)
// =============================================================================================
static void test_spec_verify_sampled() {
  std::printf("[Test 4] launch_spec_verify_sampled\n");
  Rng rng(606);

  // 4A. T=0 exact deterministic parity with launch_spec_accept_greedy (50 random blocks, unsorted input).
  {
    const int B = 8, M = 32;
    DevBuf<int32_t> d_tids(B * M), d_drafts(B), d_target_arg(B);
    DevBuf<float> d_tlg(B * M);
    DevBuf<int32_t> d_out_spec(1 + B), d_next_a(1);
    DevBuf<int32_t> d_ref_cnt(1), d_ref_toks(B), d_ref_next(1);

    for (int trial = 0; trial < 50; ++trial) {
      std::vector<int32_t> tids(B * M), drafts(B), targ(B);
      std::vector<float> tlg(B * M);
      drafts[0] = int32_t(rng.below(1000));
      for (int p = 0; p < B; ++p) {
        for (int j = 0; j < M; ++j) {
          tids[p * M + j] = int32_t(p * 100 + j);
          tlg[p * M + j] = float(rng.uni(-5.0, 5.0));
        }
        // Shuffle to ensure unsorted top-M is handled properly.
        int best_j = 0;
        for (int j = 1; j < M; ++j) {
          if (tlg[p * M + j] > tlg[p * M + best_j] ||
              (tlg[p * M + j] == tlg[p * M + best_j] && tids[p * M + j] < tids[p * M + best_j])) {
            best_j = j;
          }
        }
        targ[p] = tids[p * M + best_j];
        if (p + 1 < B) {
          // Match ~60% of drafts to test 0, partial, and full acceptance.
          drafts[p + 1] = (rng.uni(0.0, 1.0) < 0.6) ? targ[p] : int32_t(rng.below(1000));
        }
      }
      d_tids.upload(tids);
      d_tlg.upload(tlg);
      d_drafts.upload(drafts);
      d_target_arg.upload(targ);

      SamplingConfig cfg{};
      cfg.temperature = 0.0f;
      LAUNCH_OK(launch_spec_verify_sampled(d_tids.ptr, d_tlg.ptr, M, d_drafts.ptr, nullptr, B, cfg, d_out_spec.ptr,
                                           nullptr, d_next_a.ptr));
      LAUNCH_OK(launch_spec_accept_greedy(d_drafts.ptr, d_target_arg.ptr, d_ref_cnt.ptr, d_ref_toks.ptr, d_ref_next.ptr,
                                          B, nullptr));
      SYNC_OK();

      auto spec = d_out_spec.download();
      auto na = d_next_a.download();
      auto rc = d_ref_cnt.download();
      auto rt = d_ref_toks.download();
      auto rn = d_ref_next.download();
      BF_REQUIRE(spec[0] == rc[0] && na[0] == rn[0], "T=0 trial=%d cnt=%d/%d next=%d/%d", trial, spec[0], rc[0], na[0],
                 rn[0]);
      for (int i = 0; i < rc[0]; ++i) {
        BF_REQUIRE(spec[1 + i] == rt[i], "T=0 trial=%d tok[%d]=%d/%d", trial, i, spec[1 + i], rt[i]);
      }
    }
  }

  // 4B. Non-null draft_probs MUST be rejected (strictly exact Dirac q(d)=1 0-TV verification),
  //     plus T>0 exact 0-TV distribution check (Dirac Dual-SAM).
  {
    const int B = 4, M = 12;
    const float temp = 0.85f;
    const int top_k = 8;
    const float top_p = 0.90f;

    std::vector<int32_t> tids(B * M);
    std::vector<float> tlg(B * M);
    for (int p = 0; p < B; ++p) {
      for (int j = 0; j < M; ++j) {
        tids[p * M + j] = j;
        tlg[p * M + j] = 2.0f - 0.35f * float(j) + 0.05f * float(p);
      }
    }
    // Compute exact ground-truth target distribution p_0(0..M-1).
    std::vector<double> p0(M, 0.0);
    {
      double sum = 0.0;
      for (int j = 0; j < top_k; ++j) {
        p0[j] = std::exp((double(tlg[j]) - double(tlg[0])) / double(temp));
        sum += p0[j];
      }
      for (int j = 0; j < top_k; ++j) p0[j] /= sum;
      double cum = 0.0;
      int cut = 1;
      for (int j = 0; j < top_k; ++j) {
        cum += p0[j];
        cut = j + 1;
        if (cum >= double(top_p)) break;
      }
      for (int j = cut; j < M; ++j) p0[j] = 0.0;
      for (int j = 0; j < cut; ++j) p0[j] /= cum;
    }

    DevBuf<int32_t> d_tids(B * M), d_drafts(B), d_out(1 + B);
    DevBuf<float> d_tlg(B * M), d_bad_probs(B);
    d_tids.upload(tids);
    d_tlg.upload(tlg);
    d_bad_probs.upload({1.0f, 0.5f, 0.5f, 0.5f});

    // Dirac point-mass draft on token 2 (which is NOT the mode!) -> verifies exact 0-TV residual sampling.
    std::vector<int32_t> drafts = {0, 2, 1, 0};
    d_drafts.upload(drafts);

    SamplingConfig cfg{};
    cfg.temperature = temp;
    cfg.top_k = top_k;
    cfg.top_p = top_p;
    cfg.seed = 0x123456789abcdef0ull;

    // P0-2 check: non-null draft_probs MUST return cudaErrorInvalidValue (1).
    const int rc_bad =
        launch_spec_verify_sampled(d_tids.ptr, d_tlg.ptr, M, d_drafts.ptr, d_bad_probs.ptr, B, cfg, d_out.ptr, nullptr);
    BF_REQUIRE(rc_bad == static_cast<int>(cudaErrorInvalidValue),
               "non-null draft_probs must return cudaErrorInvalidValue (1), got %d", rc_bad);

    const int N_TRIALS = 8000;
    std::vector<int> counts(M, 0);

    for (int s = 0; s < N_TRIALS; ++s) {
      cfg.step_idx = static_cast<uint64_t>(s);
      LAUNCH_OK(launch_spec_verify_sampled(d_tids.ptr, d_tlg.ptr, M, d_drafts.ptr, nullptr, B, cfg, d_out.ptr, nullptr));
      SYNC_OK();
      auto out = d_out.download();
      BF_REQUIRE(out[0] >= 1 && out[0] <= B, "invalid accepted count %d", out[0]);
      const int tok0 = out[1];
      BF_REQUIRE(tok0 >= 0 && tok0 < M, "out-of-range sampled token %d", tok0);
      if (tok0 >= 0 && tok0 < M) ++counts[tok0];
    }

    double tv = 0.0;
    for (int j = 0; j < M; ++j) {
      const double emp = double(counts[j]) / double(N_TRIALS);
      tv += 0.5 * std::abs(emp - p0[j]);
    }
    std::printf("  [0-TV check] Dirac Dual-SAM N=%d empirical TV = %.5f\n", N_TRIALS, tv);
    BF_REQUIRE(tv < 0.025, "0-TV check failed: TV=%.5f (expected < 0.025)", tv);
    // Also verify zero probability tokens were NEVER sampled.
    for (int j = 0; j < M; ++j) {
      if (p0[j] == 0.0) BF_REQUIRE(counts[j] == 0, "truncated token %d sampled %d times!", j, counts[j]);
    }
  }

  // 4C. Global seen_bitmap + in-block presence_penalty exact equivalence between block=1 and block=8 (P0-3).
  {
    const int B = 8, M = 12, V = 16;
    const float pen = 1.5f;
    std::vector<int32_t> tids(B * M);
    std::vector<float> tlg(B * M);
    for (int p = 0; p < B; ++p) {
      for (int j = 0; j < M; ++j) {
        tids[p * M + j] = j;
        tlg[p * M + j] = 2.4f - 0.30f * float(j) + 0.04f * float(p);
      }
    }
    // Pre-block history: tokens 0 and 3 were previously generated; anchor draft_tokens[0]=1 is NOT in seen_bitmap
    // (simulating last prompt token, proving draft_tokens[0] is NOT penalized unless in seen_bitmap).
    std::vector<uint8_t> h_seen(V, 0u);
    h_seen[0] = 1u;
    h_seen[3] = 1u;
    // Draft chain that will match greedy sequence under presence_penalty=1.5!
    std::vector<int32_t> drafts = {1, 2, 4, 5, 6, 7, 8, 9};

    DevBuf<int32_t> d_tids(B * M), d_drafts(B), d_out_b8(1 + B), d_out_b1(2);
    DevBuf<float> d_tlg(B * M);
    DevBuf<uint8_t> d_seen(V), d_seen_step(V);
    d_tids.upload(tids);
    d_tlg.upload(tlg);
    d_drafts.upload(drafts);
    d_seen.upload(h_seen);

    // Greedy (T=0) parity: block=8 vs serial block=1 updating seen_bitmap after each emitted token.
    {
      SamplingConfig gcfg{};
      gcfg.temperature = 0.0f;
      gcfg.presence_penalty = pen;
      // Pick drafts matching serial block=1 greedily so all 8 positions are exercised.
      std::vector<uint8_t> sim_seen = h_seen;
      std::vector<int32_t> serial_toks(B);
      std::vector<int32_t> greedy_drafts(B, 1);  // anchor = 1 (not in seen_bitmap)
      for (int p = 0; p < B; ++p) {
        d_seen_step.upload(sim_seen);
        DevBuf<int32_t> d_anc(1);
        d_anc.upload({greedy_drafts[p]});
        LAUNCH_OK(launch_spec_verify_sampled(d_tids.ptr + p * M, d_tlg.ptr + p * M, M, d_anc.ptr, nullptr, 1, gcfg,
                                             d_out_b1.ptr, nullptr, nullptr, d_seen_step.ptr, V));
        SYNC_OK();
        auto ob1 = d_out_b1.download();
        serial_toks[p] = ob1[1];
        sim_seen[ob1[1]] = 1u;
        if (p + 1 < B) greedy_drafts[p + 1] = ob1[1];
      }
      d_drafts.upload(greedy_drafts);
      LAUNCH_OK(launch_spec_verify_sampled(d_tids.ptr, d_tlg.ptr, M, d_drafts.ptr, nullptr, B, gcfg, d_out_b8.ptr,
                                           nullptr, nullptr, d_seen.ptr, V));
      SYNC_OK();
      auto ob8 = d_out_b8.download();
      BF_REQUIRE(ob8[0] == B, "presence_penalty T=0 block=8 accepted=%d expected=%d", ob8[0], B);
      for (int p = 0; p < B; ++p) {
        BF_REQUIRE(ob8[1 + p] == serial_toks[p], "presence_penalty T=0 pos=%d block8=%d serial_block1=%d", p,
                   ob8[1 + p], serial_toks[p]);
      }
    }

    // Sampled (T>0) parity: block=8 vs block=1 empirical distributions at pos=0 (seen={0,3}) and
    // pos=1 conditioned on accepting draft_tokens[1]=2 (seen={0,3,2}).
    {
      d_drafts.upload(drafts);
      SamplingConfig scfg{};
      scfg.temperature = 0.8f;
      scfg.top_k = 10;
      scfg.top_p = 0.95f;
      scfg.presence_penalty = pen;
      scfg.seed = 0xfeedfacecafebeefull;

      const int N_TRIALS = 6000;
      std::vector<int> c_b8_p0(M, 0), c_b1_p0(M, 0);
      std::vector<int> c_b8_p1(M, 0), c_b1_p1(M, 0);
      int n_b8_p1 = 0;

      std::vector<uint8_t> h_seen_p1 = h_seen;
      h_seen_p1[drafts[1]] = 1u;
      DevBuf<uint8_t> d_seen_p1(V);
      d_seen_p1.upload(h_seen_p1);

      for (int s = 0; s < N_TRIALS; ++s) {
        scfg.step_idx = static_cast<uint64_t>(s);
        LAUNCH_OK(launch_spec_verify_sampled(d_tids.ptr, d_tlg.ptr, M, d_drafts.ptr, nullptr, B, scfg, d_out_b8.ptr,
                                             nullptr, nullptr, d_seen.ptr, V));
        LAUNCH_OK(launch_spec_verify_sampled(d_tids.ptr, d_tlg.ptr, M, d_drafts.ptr, nullptr, 1, scfg, d_out_b1.ptr,
                                             nullptr, nullptr, d_seen.ptr, V));
        SYNC_OK();
        auto ob8 = d_out_b8.download();
        auto ob1 = d_out_b1.download();
        ++c_b8_p0[ob8[1]];
        ++c_b1_p0[ob1[1]];
        if (ob8[0] >= 2) {
          ++c_b8_p1[ob8[2]];
          ++n_b8_p1;
        }
        // Serial block=1 at pos=1 with updated seen_bitmap = {0, 3, drafts[1]}.
        LAUNCH_OK(launch_spec_verify_sampled(d_tids.ptr + M, d_tlg.ptr + M, M, d_drafts.ptr + 1, nullptr, 1, scfg,
                                             d_out_b1.ptr, nullptr, nullptr, d_seen_p1.ptr, V));
        SYNC_OK();
        auto ob1_p1 = d_out_b1.download();
        ++c_b1_p1[ob1_p1[1]];
      }

      double tv_p0 = 0.0, tv_p1 = 0.0;
      for (int j = 0; j < M; ++j) {
        tv_p0 += 0.5 * std::abs(double(c_b8_p0[j]) / double(N_TRIALS) - double(c_b1_p0[j]) / double(N_TRIALS));
        if (n_b8_p1 > 0) {
          tv_p1 += 0.5 * std::abs(double(c_b8_p1[j]) / double(n_b8_p1) - double(c_b1_p1[j]) / double(N_TRIALS));
        }
      }
      std::printf("  [presence_penalty 0-TV] block=8 vs block=1: TV(pos0)=%.5f TV(pos1, n=%d)=%.5f\n", tv_p0, n_b8_p1,
                  tv_p1);
      BF_REQUIRE(n_b8_p1 > 400 && tv_p0 < 0.03 && tv_p1 < 0.045,
                 "presence_penalty block=8 vs block=1 TV mismatch: n=%d tv_p0=%.5f tv_p1=%.5f", n_b8_p1, tv_p0, tv_p1);
    }
  }
}

// =============================================================================================
// Test 5: FP8 E4M3 KV-Cache QSA (dense, sparse, devpos decode/verify, extreme outlier scales)
// =============================================================================================
static void test_qsa_fp8() {
  std::printf("[Test 5] launch_qsa_step_fp8 + launch_qsa_decode_devpos_fp8 + outlier test\n");
  Rng rng(707);

  QsaConfig cfg{};
  cfg.heads = 8;
  cfg.kv_heads = 2;
  cfg.head_dim = 128;
  cfg.rotary_dim = 32;
  cfg.index_heads = 2;
  cfg.index_head_dim = 64;
  cfg.budget = 16;          // sparse kicks in once pos + 1 > 16
  cfg.compress_ratio = 4;
  cfg.centered_norm = 1;

  const int max_ctx = 64;
  const int prefill_rows = 24;  // crosses sparse threshold (24 > 16)!
  const int verify_rows = 4;

  auto h_qn = rand_bf16(rng, cfg.head_dim, -0.2, 0.2);
  auto h_kn = rand_bf16(rng, cfg.head_dim, -0.2, 0.2);
  auto h_iqn = rand_bf16(rng, cfg.index_head_dim, -0.2, 0.2);
  auto h_ikn = rand_bf16(rng, cfg.index_head_dim, -0.2, 0.2);

  DevBuf<uint16_t> d_qnw(h_qn.size()), d_knw(h_kn.size()), d_iqnw(h_iqn.size()), d_iknw(h_ikn.size());
  d_qnw.upload(h_qn);
  d_knw.upload(h_kn);
  d_iqnw.upload(h_iqn);
  d_iknw.upload(h_ikn);

  // BF16 reference caches vs FP8 caches + FP32 scales
  DevBuf<uint16_t> kc_bf(size_t(cfg.kv_heads) * max_ctx * cfg.head_dim);
  DevBuf<uint16_t> vc_bf(size_t(cfg.kv_heads) * max_ctx * cfg.head_dim);
  DevBuf<uint16_t> ikc_bf(size_t(max_ctx) * cfg.index_head_dim);
  DevBuf<uint8_t> kc_fp8(size_t(cfg.kv_heads) * max_ctx * cfg.head_dim);
  DevBuf<uint8_t> vc_fp8(size_t(cfg.kv_heads) * max_ctx * cfg.head_dim);
  DevBuf<float> ksc_fp8(size_t(cfg.kv_heads) * max_ctx);
  DevBuf<float> vsc_fp8(size_t(cfg.kv_heads) * max_ctx);
  DevBuf<uint16_t> ikc_fp8(size_t(max_ctx) * cfg.index_head_dim);
  kc_bf.zero();
  vc_bf.zero();
  ikc_bf.zero();
  kc_fp8.zero();
  vc_fp8.zero();
  ksc_fp8.zero();
  vsc_fp8.zero();
  ikc_fp8.zero();

  const size_t ws_b = qsa_workspace_bytes(prefill_rows, max_ctx, cfg);
  DevBuf<uint8_t> ws(ws_b);

  // 5A. Prefill (dense rows 0..15 + sparse rows 16..23) WITH huge outlier channels (+-4000.0 in V)!
  {
    auto h_qg = rand_bf16(rng, size_t(prefill_rows) * cfg.heads * 2 * cfg.head_dim, -1.0, 1.0);
    auto h_k = rand_bf16(rng, size_t(prefill_rows) * cfg.kv_heads * cfg.head_dim, -1.0, 1.0);
    auto h_v = rand_bf16(rng, size_t(prefill_rows) * cfg.kv_heads * cfg.head_dim, -1.0, 1.0);
    auto h_iqk = rand_bf16(rng, size_t(prefill_rows) * (cfg.index_heads + 1) * cfg.index_head_dim, -1.0, 1.0);
    // Inject extreme outliers (> 10x FP8 E4M3 max 448) into V at tokens 3 and 19!
    h_v[(3 * cfg.kv_heads + 0) * cfg.head_dim + 7] = h_f2bf(4096.0f);
    h_v[(19 * cfg.kv_heads + 1) * cfg.head_dim + 42] = h_f2bf(-3584.0f);

    DevBuf<uint16_t> d_qg(h_qg.size()), d_k(h_k.size()), d_v(h_v.size()), d_iqk(h_iqk.size());
    d_qg.upload(h_qg);
    d_k.upload(h_k);
    d_v.upload(h_v);
    d_iqk.upload(h_iqk);
    DevBuf<uint16_t> out_bf(size_t(prefill_rows) * cfg.heads * cfg.head_dim);
    DevBuf<uint16_t> out_fp8(size_t(prefill_rows) * cfg.heads * cfg.head_dim);

    LAUNCH_OK(launch_qsa_step(d_qg.ptr, d_k.ptr, d_v.ptr, d_iqk.ptr, d_qnw.ptr, d_knw.ptr, d_iqnw.ptr, d_iknw.ptr,
                              kc_bf.ptr, vc_bf.ptr, ikc_bf.ptr, out_bf.ptr, nullptr, nullptr, ws.ptr, prefill_rows, 0,
                              max_ctx, cfg, nullptr));
    LAUNCH_OK(launch_qsa_step_fp8(d_qg.ptr, d_k.ptr, d_v.ptr, d_iqk.ptr, d_qnw.ptr, d_knw.ptr, d_iqnw.ptr, d_iknw.ptr,
                                  kc_fp8.ptr, vc_fp8.ptr, ksc_fp8.ptr, vsc_fp8.ptr, ikc_fp8.ptr, out_fp8.ptr, nullptr,
                                  nullptr, ws.ptr, prefill_rows, 0, max_ctx, cfg, nullptr));
    SYNC_OK();

    const auto st = compare_vec(bf16_to_f32(out_fp8.download()), bf16_to_f32(out_bf.download()));
    BF_REQUIRE(st.non_finite == 0 && st.cosine > 0.995 && st.rel_rmse < 0.08,
               "QSA FP8 prefill+outlier non_finite=%d cos=%.6f rel_rmse=%.5f max_abs=%.4f", st.non_finite, st.cosine,
               st.rel_rmse, st.max_abs);
  }

  // 5B. Single-row devpos decode at pos = 24 (sparse!)
  {
    auto h_qg = rand_bf16(rng, size_t(cfg.heads) * 2 * cfg.head_dim, -1.0, 1.0);
    auto h_k = rand_bf16(rng, size_t(cfg.kv_heads) * cfg.head_dim, -1.0, 1.0);
    auto h_v = rand_bf16(rng, size_t(cfg.kv_heads) * cfg.head_dim, -1.0, 1.0);
    auto h_iqk = rand_bf16(rng, size_t(cfg.index_heads + 1) * cfg.index_head_dim, -1.0, 1.0);
    DevBuf<uint16_t> d_qg(h_qg.size()), d_k(h_k.size()), d_v(h_v.size()), d_iqk(h_iqk.size());
    d_qg.upload(h_qg);
    d_k.upload(h_k);
    d_v.upload(h_v);
    d_iqk.upload(h_iqk);
    DevBuf<int32_t> d_pos(1);
    d_pos.upload({prefill_rows});
    DevBuf<uint16_t> out_bf(size_t(cfg.heads) * cfg.head_dim), out_fp8(size_t(cfg.heads) * cfg.head_dim);

    LAUNCH_OK(launch_qsa_decode_devpos(d_qg.ptr, d_k.ptr, d_v.ptr, d_iqk.ptr, d_qnw.ptr, d_knw.ptr, d_iqnw.ptr,
                                       d_iknw.ptr, kc_bf.ptr, vc_bf.ptr, ikc_bf.ptr, out_bf.ptr, ws.ptr, d_pos.ptr,
                                       max_ctx, cfg, nullptr));
    LAUNCH_OK(launch_qsa_decode_devpos_fp8(d_qg.ptr, d_k.ptr, d_v.ptr, d_iqk.ptr, d_qnw.ptr, d_knw.ptr, d_iqnw.ptr,
                                           d_iknw.ptr, kc_fp8.ptr, vc_fp8.ptr, ksc_fp8.ptr, vsc_fp8.ptr, ikc_fp8.ptr,
                                           out_fp8.ptr, ws.ptr, d_pos.ptr, max_ctx, cfg, nullptr));
    SYNC_OK();

    const auto st = compare_vec(bf16_to_f32(out_fp8.download()), bf16_to_f32(out_bf.download()));
    BF_REQUIRE(st.non_finite == 0 && st.cosine > 0.995 && st.rel_rmse < 0.08,
               "QSA FP8 decode_devpos non_finite=%d cos=%.6f rel_rmse=%.5f", st.non_finite, st.cosine, st.rel_rmse);

    // Out-of-range position safety: must emit zeros without crashing.
    d_pos.upload({max_ctx + 5});
    LAUNCH_OK(launch_qsa_decode_devpos_fp8(d_qg.ptr, d_k.ptr, d_v.ptr, d_iqk.ptr, d_qnw.ptr, d_knw.ptr, d_iqnw.ptr,
                                           d_iknw.ptr, kc_fp8.ptr, vc_fp8.ptr, ksc_fp8.ptr, vsc_fp8.ptr, ikc_fp8.ptr,
                                           out_fp8.ptr, ws.ptr, d_pos.ptr, max_ctx, cfg, nullptr));
    SYNC_OK();
    auto oob = out_fp8.download();
    bool all_zero = std::all_of(oob.begin(), oob.end(), [](uint16_t v) { return v == 0; });
    BF_REQUIRE(all_zero, "QSA FP8 out-of-range d_pos did not zero output");
  }

  // 5C. Multi-row devpos verify at pos = 25..28
  {
    auto h_qg = rand_bf16(rng, size_t(verify_rows) * cfg.heads * 2 * cfg.head_dim, -1.0, 1.0);
    auto h_k = rand_bf16(rng, size_t(verify_rows) * cfg.kv_heads * cfg.head_dim, -1.0, 1.0);
    auto h_v = rand_bf16(rng, size_t(verify_rows) * cfg.kv_heads * cfg.head_dim, -1.0, 1.0);
    auto h_iqk = rand_bf16(rng, size_t(verify_rows) * (cfg.index_heads + 1) * cfg.index_head_dim, -1.0, 1.0);
    DevBuf<uint16_t> d_qg(h_qg.size()), d_k(h_k.size()), d_v(h_v.size()), d_iqk(h_iqk.size());
    d_qg.upload(h_qg);
    d_k.upload(h_k);
    d_v.upload(h_v);
    d_iqk.upload(h_iqk);
    DevBuf<int32_t> d_pos(1);
    d_pos.upload({prefill_rows + 1});
    DevBuf<uint16_t> out_bf(size_t(verify_rows) * cfg.heads * cfg.head_dim);
    DevBuf<uint16_t> out_fp8(size_t(verify_rows) * cfg.heads * cfg.head_dim);

    LAUNCH_OK(launch_qsa_verify_devpos(d_qg.ptr, d_k.ptr, d_v.ptr, d_iqk.ptr, d_qnw.ptr, d_knw.ptr, d_iqnw.ptr,
                                       d_iknw.ptr, kc_bf.ptr, vc_bf.ptr, ikc_bf.ptr, out_bf.ptr, ws.ptr, d_pos.ptr,
                                       verify_rows, max_ctx, cfg, nullptr));
    LAUNCH_OK(launch_qsa_verify_devpos_fp8(d_qg.ptr, d_k.ptr, d_v.ptr, d_iqk.ptr, d_qnw.ptr, d_knw.ptr, d_iqnw.ptr,
                                           d_iknw.ptr, kc_fp8.ptr, vc_fp8.ptr, ksc_fp8.ptr, vsc_fp8.ptr, ikc_fp8.ptr,
                                           out_fp8.ptr, ws.ptr, d_pos.ptr, verify_rows, max_ctx, cfg, nullptr));
    SYNC_OK();

    const auto st = compare_vec(bf16_to_f32(out_fp8.download()), bf16_to_f32(out_bf.download()));
    BF_REQUIRE(st.non_finite == 0 && st.cosine > 0.995 && st.rel_rmse < 0.08,
               "QSA FP8 verify_devpos non_finite=%d cos=%.6f rel_rmse=%.5f", st.non_finite, st.cosine, st.rel_rmse);
  }

  // 5D. Multi-slot batched FP8 KV decode (mixed dense pos=5 + sparse pos=29,34, bit-identical to single-slot!)
  {
    constexpr int B = 3;
    const int slot_pos[B] = {5, 29, 34};  // slot 0 dense (<=16), slots 1&2 sparse (>16)
    const size_t kv_n = size_t(cfg.kv_heads) * max_ctx * cfg.head_dim;
    const size_t sc_n = size_t(cfg.kv_heads) * max_ctx;
    const size_t ik_n = size_t(max_ctx) * cfg.index_head_dim;

    std::vector<std::unique_ptr<DevBuf<uint8_t>>> skc, svc, rkc, rvc;
    std::vector<std::unique_ptr<DevBuf<float>>> sks, svs, rks, rvs;
    std::vector<std::unique_ptr<DevBuf<uint16_t>>> sik, rik;
    for (int b = 0; b < B; ++b) {
      skc.emplace_back(std::make_unique<DevBuf<uint8_t>>(kv_n));
      svc.emplace_back(std::make_unique<DevBuf<uint8_t>>(kv_n));
      sks.emplace_back(std::make_unique<DevBuf<float>>(sc_n));
      svs.emplace_back(std::make_unique<DevBuf<float>>(sc_n));
      sik.emplace_back(std::make_unique<DevBuf<uint16_t>>(ik_n));
      rkc.emplace_back(std::make_unique<DevBuf<uint8_t>>(kv_n));
      rvc.emplace_back(std::make_unique<DevBuf<uint8_t>>(kv_n));
      rks.emplace_back(std::make_unique<DevBuf<float>>(sc_n));
      rvs.emplace_back(std::make_unique<DevBuf<float>>(sc_n));
      rik.emplace_back(std::make_unique<DevBuf<uint16_t>>(ik_n));
      skc.back()->zero();
      svc.back()->zero();
      sks.back()->zero();
      svs.back()->zero();
      sik.back()->zero();
      rkc.back()->zero();
      rvc.back()->zero();
      rks.back()->zero();
      rvs.back()->zero();
      rik.back()->zero();

      // Prefill each slot independently to slot_pos[b] tokens with identical random inputs
      const int plen = slot_pos[b];
      auto pqg = rand_bf16(rng, size_t(plen) * cfg.heads * 2 * cfg.head_dim, -1.0, 1.0);
      auto pk = rand_bf16(rng, size_t(plen) * cfg.kv_heads * cfg.head_dim, -1.0, 1.0);
      auto pv = rand_bf16(rng, size_t(plen) * cfg.kv_heads * cfg.head_dim, -1.0, 1.0);
      auto piqk = rand_bf16(rng, size_t(plen) * (cfg.index_heads + 1) * cfg.index_head_dim, -1.0, 1.0);
      DevBuf<uint16_t> d_pqg(pqg.size()), d_pk(pk.size()), d_pv(pv.size()), d_piqk(piqk.size());
      DevBuf<uint16_t> d_pout(size_t(plen) * cfg.heads * cfg.head_dim);
      d_pqg.upload(pqg);
      d_pk.upload(pk);
      d_pv.upload(pv);
      d_piqk.upload(piqk);
      DevBuf<uint8_t> pws(qsa_workspace_bytes(plen, max_ctx, cfg));
      LAUNCH_OK(launch_qsa_step_fp8(d_pqg.ptr, d_pk.ptr, d_pv.ptr, d_piqk.ptr, d_qnw.ptr, d_knw.ptr, d_iqnw.ptr,
                                    d_iknw.ptr, skc[b]->ptr, svc[b]->ptr, sks[b]->ptr, svs[b]->ptr, sik[b]->ptr,
                                    d_pout.ptr, nullptr, nullptr, pws.ptr, plen, 0, max_ctx, cfg, nullptr));
      LAUNCH_OK(launch_qsa_step_fp8(d_pqg.ptr, d_pk.ptr, d_pv.ptr, d_piqk.ptr, d_qnw.ptr, d_knw.ptr, d_iqnw.ptr,
                                    d_iknw.ptr, rkc[b]->ptr, rvc[b]->ptr, rks[b]->ptr, rvs[b]->ptr, rik[b]->ptr,
                                    d_pout.ptr, nullptr, nullptr, pws.ptr, plen, 0, max_ctx, cfg, nullptr));
    }

    // Batched decode inputs for all B slots simultaneously
    auto b_qg = rand_bf16(rng, size_t(B) * cfg.heads * 2 * cfg.head_dim, -1.0, 1.0);
    auto b_k = rand_bf16(rng, size_t(B) * cfg.kv_heads * cfg.head_dim, -1.0, 1.0);
    auto b_v = rand_bf16(rng, size_t(B) * cfg.kv_heads * cfg.head_dim, -1.0, 1.0);
    auto b_iqk = rand_bf16(rng, size_t(B) * (cfg.index_heads + 1) * cfg.index_head_dim, -1.0, 1.0);
    DevBuf<uint16_t> d_bqg(b_qg.size()), d_bk(b_k.size()), d_bv(b_v.size()), d_biqk(b_iqk.size());
    d_bqg.upload(b_qg);
    d_bk.upload(b_k);
    d_bv.upload(b_v);
    d_biqk.upload(b_iqk);

    std::vector<uint8_t*> h_kc(B), h_vc(B);
    std::vector<float*> h_ks(B), h_vs(B);
    std::vector<uint16_t*> h_ik(B);
    std::vector<int32_t> h_pos(B);
    for (int b = 0; b < B; ++b) {
      h_kc[b] = skc[b]->ptr;
      h_vc[b] = svc[b]->ptr;
      h_ks[b] = sks[b]->ptr;
      h_vs[b] = svs[b]->ptr;
      h_ik[b] = sik[b]->ptr;
      h_pos[b] = slot_pos[b];
    }
    DevBuf<uint8_t*> d_kc_tab(B), d_vc_tab(B);
    DevBuf<float*> d_ks_tab(B), d_vs_tab(B);
    DevBuf<uint16_t*> d_ik_tab(B);
    DevBuf<int32_t> d_pos_tab(B);
    d_kc_tab.upload(h_kc);
    d_vc_tab.upload(h_vc);
    d_ks_tab.upload(h_ks);
    d_vs_tab.upload(h_vs);
    d_ik_tab.upload(h_ik);
    d_pos_tab.upload(h_pos);

    const size_t row_out = size_t(cfg.heads) * cfg.head_dim;
    DevBuf<uint16_t> out_bat(size_t(B) * row_out), out_ref(size_t(B) * row_out);
    LAUNCH_OK(launch_qsa_decode_batched_fp8(d_bqg.ptr, d_bk.ptr, d_bv.ptr, d_biqk.ptr, d_qnw.ptr, d_knw.ptr, d_iqnw.ptr,
                                            d_iknw.ptr, d_kc_tab.ptr, d_vc_tab.ptr, d_ks_tab.ptr, d_vs_tab.ptr,
                                            d_ik_tab.ptr, out_bat.ptr, ws.ptr, d_pos_tab.ptr, B, max_ctx, cfg, nullptr,
                                            /*active_max_pos=*/34));

    const size_t row_qg = size_t(cfg.heads) * 2 * cfg.head_dim;
    const size_t row_kv = size_t(cfg.kv_heads) * cfg.head_dim;
    const size_t row_iqk = size_t(cfg.index_heads + 1) * cfg.index_head_dim;
    for (int b = 0; b < B; ++b) {
      LAUNCH_OK(launch_qsa_step_fp8(d_bqg.ptr + size_t(b) * row_qg, d_bk.ptr + size_t(b) * row_kv,
                                    d_bv.ptr + size_t(b) * row_kv, d_biqk.ptr + size_t(b) * row_iqk, d_qnw.ptr,
                                    d_knw.ptr, d_iqnw.ptr, d_iknw.ptr, rkc[b]->ptr, rvc[b]->ptr, rks[b]->ptr,
                                    rvs[b]->ptr, rik[b]->ptr, out_ref.ptr + size_t(b) * row_out, nullptr, nullptr,
                                    ws.ptr, 1, slot_pos[b], max_ctx, cfg, nullptr));
    }
    SYNC_OK();

    auto hb = out_bat.download(), hr = out_ref.download();
    BF_REQUIRE(hb == hr, "QSA FP8 decode_batched must be bit-identical to single-slot launch_qsa_step_fp8");
  }
}

// =============================================================================================
// Test 6: Fast Row-Parallel Tiny-N Linear (launch_prefill_tiny_linear vs launch_gemv)
// =============================================================================================
static void test_prefill_tiny_linear() {
  std::printf("[Test 6] launch_prefill_tiny_linear (BF16 / W8A16 / MXFP8 / NVFP4)\n");
  Rng rng(808);

  struct Shape {
    int rows, N, K;
  };
  const Shape shapes[] = {
      {2048, 1, 2048},   // shared_expert_gate
      {2048, 4, 256},    // hc.inject
      {2048, 32, 2048},  // gdn.in_a / in_b
      {523, 7, 256},     // non-aligned rows & N with R_PER_WARP=2
      {35, 7, 256},      // non-aligned rows & N (R_PER_WARP=1, N_CAP=16)
      {16, 4, 256},      // fallback (rows < 32)
      {64, 40, 256},     // fallback (N > 32)
  };
  const WeightFormat fmts[] = {WeightFormat::BF16, WeightFormat::W8A16, WeightFormat::MXFP8, WeightFormat::NVFP4};
  const char* fmt_names[] = {"BF16", "W8A16", "MXFP8", "NVFP4"};

  for (const auto& sh : shapes) {
    auto hx = rand_bf16(rng, size_t(sh.rows) * sh.K, -1.5, 1.5);
    auto hw = rand_bf16(rng, size_t(sh.N) * sh.K, -0.5, 0.5);
    DevBuf<uint16_t> dx(hx.size()), dw_bf(hw.size());
    dx.upload(hx);
    dw_bf.upload(hw);

    for (int fi = 0; fi < 4; ++fi) {
      const WeightFormat fmt = fmts[fi];
      DevBuf<int8_t> dw_i8(fmt == WeightFormat::W8A16 ? hw.size() : 1);
      DevBuf<float> drs(fmt == WeightFormat::W8A16 ? sh.N : 1);
      DevBuf<uint8_t> dw_fp8(fmt == WeightFormat::MXFP8 ? hw.size() : 1);
      DevBuf<uint8_t> ds_fp8(fmt == WeightFormat::MXFP8 ? size_t(sh.N) * (sh.K / 32) : 1);
      std::unique_ptr<Nvfp4DevWeight> nv;
      Weight w{};

      if (fmt == WeightFormat::BF16) {
        w.format = WeightFormat::BF16;
        w.weight = dw_bf.ptr;
      } else if (fmt == WeightFormat::W8A16) {
        LAUNCH_OK(launch_quantize_w8a16(dw_bf.ptr, dw_i8.ptr, drs.ptr, sh.N, sh.K, nullptr));
        SYNC_OK();
        w.format = WeightFormat::W8A16;
        w.weight = dw_i8.ptr;
        w.row_scale = drs.ptr;
      } else if (fmt == WeightFormat::MXFP8) {
        std::vector<uint8_t> hq(size_t(sh.N) * sh.K);
        std::vector<uint8_t> hs(size_t(sh.N) * (sh.K / 32));
        for (auto& b : hq) {
          const uint32_t e = 1u + rng.below(10u);  // normal E4M3 exponent 1..10 (no NaN)
          const uint32_t m = rng.below(8u);
          const uint32_t sgn = rng.below(2u) << 7;
          b = static_cast<uint8_t>(sgn | (e << 3) | m);
        }
        for (auto& b : hs) b = static_cast<uint8_t>(124u + rng.below(7u));  // 2^-3 .. 2^3
        dw_fp8.upload(hq);
        ds_fp8.upload(hs);
        w.format = WeightFormat::MXFP8;
        w.weight = dw_fp8.ptr;
        w.scale = ds_fp8.ptr;
      } else {
        nv.reset(new Nvfp4DevWeight(hw, sh.N, sh.K));
        w = nv->as_weight();
      }

      DevBuf<uint16_t> dy_tiny(size_t(sh.rows) * sh.N), dy_ref(size_t(sh.rows) * sh.N);
      DevBuf<float> dy_tiny_f(size_t(sh.rows) * sh.N), dy_ref_f(size_t(sh.rows) * sh.N);

      LAUNCH_OK(launch_prefill_tiny_linear(w, dx.ptr, dy_tiny.ptr, sh.rows, sh.N, sh.K, nullptr, dy_tiny_f.ptr));
      LAUNCH_OK(launch_gemv(w, dx.ptr, dy_ref.ptr, dy_ref_f.ptr, sh.rows, sh.N, sh.K, nullptr));
      SYNC_OK();

      const auto st_f = compare_vec(dy_tiny_f.download(), dy_ref_f.download());
      const auto st_bf = compare_vec(bf16_to_f32(dy_tiny.download()), bf16_to_f32(dy_ref.download()));
      BF_REQUIRE(st_f.non_finite == 0 && st_f.cosine > 0.99999 && st_f.rel_rmse < 5e-4,
                 "tiny_linear F32 %s rows=%d N=%d K=%d non_finite=%d cos=%.7f rel_rmse=%.6f max_abs=%.6f",
                 fmt_names[fi], sh.rows, sh.N, sh.K, st_f.non_finite, st_f.cosine, st_f.rel_rmse, st_f.max_abs);
      BF_REQUIRE(st_bf.non_finite == 0 && st_bf.cosine > 0.9999 && st_bf.rel_rmse < 1e-2,
                 "tiny_linear BF16 %s rows=%d N=%d K=%d non_finite=%d cos=%.6f rel_rmse=%.5f max_abs=%.5f",
                 fmt_names[fi], sh.rows, sh.N, sh.K, st_bf.non_finite, st_bf.cosine, st_bf.rel_rmse, st_bf.max_abs);
    }
  }

  // Non-multiple-of-4 K edge case for BF16 and W8A16, plus y_f32-only (y == nullptr) at rows < 32.
  {
    const int rows = 40, N = 4, K = 101;
    auto hx = rand_bf16(rng, size_t(rows) * K, -1.0, 1.0);
    auto hw = rand_bf16(rng, size_t(N) * K, -0.5, 0.5);
    DevBuf<uint16_t> dx(hx.size()), dw_bf(hw.size());
    dx.upload(hx);
    dw_bf.upload(hw);
    Weight w{};
    w.format = WeightFormat::BF16;
    w.weight = dw_bf.ptr;
    DevBuf<uint16_t> dy_tiny(size_t(rows) * N), dy_ref(size_t(rows) * N);
    DevBuf<float> dy_tiny_f(size_t(rows) * N), dy_ref_f(size_t(rows) * N);
    LAUNCH_OK(launch_prefill_tiny_linear(w, dx.ptr, dy_tiny.ptr, rows, N, K, nullptr, dy_tiny_f.ptr));
    LAUNCH_OK(launch_gemv(w, dx.ptr, dy_ref.ptr, dy_ref_f.ptr, rows, N, K, nullptr));
    SYNC_OK();
    const auto st_f = compare_vec(dy_tiny_f.download(), dy_ref_f.download());
    BF_REQUIRE(st_f.non_finite == 0 && st_f.cosine > 0.99999 && st_f.rel_rmse < 1e-4,
               "tiny_linear odd-K=%d BF16 F32 cos=%.7f rel_rmse=%.6f", K, st_f.cosine, st_f.rel_rmse);

    // W8A16 odd-K + y_f32-only (y == nullptr) at rows=16 (< 32).
    DevBuf<int8_t> dw_i8(hw.size());
    DevBuf<float> drs(N);
    LAUNCH_OK(launch_quantize_w8a16(dw_bf.ptr, dw_i8.ptr, drs.ptr, N, K, nullptr));
    SYNC_OK();
    Weight w8{};
    w8.format = WeightFormat::W8A16;
    w8.weight = dw_i8.ptr;
    w8.row_scale = drs.ptr;
    const int r_small = 16;
    DevBuf<float> dy_f32_only(size_t(r_small) * N), dy_w8_ref_f(size_t(r_small) * N);
    DevBuf<uint16_t> dy_w8_ref(size_t(r_small) * N);
    LAUNCH_OK(launch_prefill_tiny_linear(w8, dx.ptr, nullptr, r_small, N, K, nullptr, dy_f32_only.ptr));
    LAUNCH_OK(launch_gemv(w8, dx.ptr, dy_w8_ref.ptr, dy_w8_ref_f.ptr, r_small, N, K, nullptr));
    SYNC_OK();
    const auto st_w8 = compare_vec(dy_f32_only.download(), dy_w8_ref_f.download());
    BF_REQUIRE(st_w8.non_finite == 0 && st_w8.cosine > 0.99999 && st_w8.rel_rmse < 1e-4,
               "tiny_linear odd-K=%d W8A16 y_f32-only cos=%.7f rel_rmse=%.6f", K, st_w8.cosine, st_w8.rel_rmse);
  }
}

// =============================================================================================
// Micro-Benchmarks (2048-row dense GEMM, MoE, and tiny-N linear vs launch_gemv)
// =============================================================================================
static void bench_prefill_mxf4() {
  if (!mxf4_device_is_sm120()) return;
  std::printf("\n[Benchmarks] 2048-token prefill micro-benchmarks\n");
  Rng rng(909);
  cudaEvent_t ev0, ev1;
  CUDA_OK(cudaEventCreate(&ev0));
  CUDA_OK(cudaEventCreate(&ev1));
  auto time_ms = [&](int iters, auto&& fn) -> float {
    for (int i = 0; i < 3; ++i) fn();
    SYNC_OK();
    CUDA_OK(cudaEventRecord(ev0));
    for (int i = 0; i < iters; ++i) fn();
    CUDA_OK(cudaEventRecord(ev1));
    CUDA_OK(cudaEventSynchronize(ev1));
    float ms = 0.0f;
    CUDA_OK(cudaEventElapsedTime(&ms, ev0, ev1));
    return ms / float(iters);
  };

  // 1. Dense GEMM: rows=2048, K=2048, N=8192 (e.g., GDN QKV / HC proj).
  {
    const int M = 2048, N = 8192, K = 2048;
    DevBuf<uint16_t> dx(size_t(M) * K), dy(size_t(M) * N);
    DevBuf<uint8_t> wq(size_t(N) * (K / 2)), ws_w(size_t(N) * (K / 16));
    dx.upload(rand_bf16(rng, size_t(M) * K, -1.0, 1.0));
    CUDA_OK(cudaMemset(wq.ptr, 0x22, wq.count));
    CUDA_OK(cudaMemset(ws_w.ptr, 0x38, ws_w.count));
    Weight w{};
    w.format = WeightFormat::NVFP4;
    w.weight = wq.ptr;
    w.scale = ws_w.ptr;
    w.global_scale = 0.01f;
    DevBuf<uint8_t> ws(gemm_nvfp4_mxf4_workspace_bytes(M, K));
    DevBuf<uint32_t> dxq(size_t(M) * (K / 8)), dxs(size_t(M) * (K / 64));
    DevBuf<float> dxsc(M);
    LAUNCH_OK(launch_quant_bf16_to_nvfp4(dx.ptr, dxq.ptr, dxs.ptr, dxsc.ptr, M, K, nullptr));

    const float ms_full =
        time_ms(10, [&] { launch_gemm_nvfp4_mxf4(dx.ptr, w, dy.ptr, nullptr, ws.ptr, M, N, K, nullptr); });
    const float ms_pq = time_ms(
        10, [&] { launch_gemm_nvfp4_mxf4_prequant(dxq.ptr, dxs.ptr, dxsc.ptr, w, dy.ptr, nullptr, M, N, K, nullptr); });
    const double tflops_pq = (2.0 * double(M) * N * K) / (double(ms_pq) * 1e9);
    std::printf("  Dense GEMM [2048 x 2048 -> 8192]: full=%.3f ms, prequant=%.3f ms (%.1f TFLOP/s)\n", ms_full, ms_pq,
                tflops_pq);
  }

  // 2. Qwen4 MoE: rows=2048, hidden=2048, inter=512, shared_inter=512, top_k=8, E=256.
  {
    const int rows = 2048, hidden = 2048, inter = 512, shared_inter = 512, top_k = 8, E = 256;
    DevBuf<uint16_t> dx(size_t(rows) * hidden), dout(size_t(rows) * hidden);
    dx.upload(rand_bf16(rng, size_t(rows) * hidden, -1.0, 1.0));
    std::vector<int32_t> hpicks(size_t(rows) * top_k);
    std::vector<uint16_t> hweights(size_t(rows) * top_k, h_f2bf(0.125f));
    for (auto& p : hpicks) p = int32_t(rng.below(E));
    DevBuf<int32_t> dpicks(hpicks.size());
    DevBuf<uint16_t> dwts(hweights.size());
    dpicks.upload(hpicks);
    dwts.upload(hweights);

    // Pack all E experts in contiguous slabs (zero repacking, realistic 256-expert footprint).
    const size_t gu_q_sz = size_t(inter) * (hidden / 2);
    const size_t gu_s_sz = size_t(inter) * (hidden / 16);
    const size_t dn_q_sz = size_t(hidden) * (inter / 2);
    const size_t dn_s_sz = size_t(hidden) * (inter / 16);
    DevBuf<uint8_t> all_gw(size_t(E) * gu_q_sz), all_gs(size_t(E) * gu_s_sz);
    DevBuf<uint8_t> all_uw(size_t(E) * gu_q_sz), all_us(size_t(E) * gu_s_sz);
    DevBuf<uint8_t> all_dw(size_t(E) * dn_q_sz), all_ds(size_t(E) * dn_s_sz);
    CUDA_OK(cudaMemset(all_gw.ptr, 0x22, all_gw.count));
    CUDA_OK(cudaMemset(all_gs.ptr, 0x38, all_gs.count));
    CUDA_OK(cudaMemset(all_uw.ptr, 0x22, all_uw.count));
    CUDA_OK(cudaMemset(all_us.ptr, 0x38, all_us.count));
    CUDA_OK(cudaMemset(all_dw.ptr, 0x22, all_dw.count));
    CUDA_OK(cudaMemset(all_ds.ptr, 0x38, all_ds.count));

    std::vector<const uint8_t*> h_gw(E), h_gs(E), h_uw(E), h_us(E), h_dw(E), h_ds(E);
    std::vector<float> h_gs_f(E, 0.01f);
    for (int e = 0; e < E; ++e) {
      h_gw[e] = all_gw.ptr + size_t(e) * gu_q_sz;
      h_gs[e] = all_gs.ptr + size_t(e) * gu_s_sz;
      h_uw[e] = all_uw.ptr + size_t(e) * gu_q_sz;
      h_us[e] = all_us.ptr + size_t(e) * gu_s_sz;
      h_dw[e] = all_dw.ptr + size_t(e) * dn_q_sz;
      h_ds[e] = all_ds.ptr + size_t(e) * dn_s_sz;
    }
    DevBuf<const uint8_t*> d_gw(E), d_gs(E), d_uw(E), d_us(E), d_dw(E), d_ds(E);
    DevBuf<float> d_gs_f(E);
    d_gw.upload(h_gw);
    d_gs.upload(h_gs);
    d_uw.upload(h_uw);
    d_us.upload(h_us);
    d_dw.upload(h_dw);
    d_ds.upload(h_ds);
    d_gs_f.upload(h_gs_f);

    ExpertTable tb{};
    tb.gate_w = d_gw.ptr;
    tb.gate_s = d_gs.ptr;
    tb.gate_gs = d_gs_f.ptr;
    tb.up_w = d_uw.ptr;
    tb.up_s = d_us.ptr;
    tb.up_gs = d_gs_f.ptr;
    tb.down_w = d_dw.ptr;
    tb.down_s = d_ds.ptr;
    tb.down_gs = d_gs_f.ptr;
    tb.num_experts = E;

    DevBuf<uint16_t> seg_w(hidden);
    seg_w.upload(rand_bf16(rng, hidden, -0.3, 0.3));
    Weight sh_g{WeightFormat::NVFP4, all_gw.ptr, all_gs.ptr, 0.01f, nullptr};
    Weight sh_u{WeightFormat::NVFP4, all_uw.ptr, all_us.ptr, 0.01f, nullptr};
    Weight sh_d{WeightFormat::NVFP4, all_dw.ptr, all_ds.ptr, 0.01f, nullptr};
    Weight sh_eg{WeightFormat::BF16, seg_w.ptr, nullptr, 1.0f, nullptr};

    DevBuf<uint8_t> ws(moe_prefill_mxf4_workspace_bytes(rows, hidden, inter, shared_inter, top_k, E));
    DevBuf<uint32_t> dxq(size_t(rows) * (hidden / 8)), dxs(size_t(rows) * (hidden / 64));
    DevBuf<float> dxsc(rows);
    LAUNCH_OK(launch_quant_bf16_to_nvfp4(dx.ptr, dxq.ptr, dxs.ptr, dxsc.ptr, rows, hidden, nullptr));

    const float ms_moe = time_ms(10, [&] {
      launch_moe_nvfp4_prefill_mxf4(dx.ptr, dpicks.ptr, dwts.ptr, tb, sh_g, sh_u, sh_d, sh_eg, dout.ptr, ws.ptr, rows,
                                    hidden, inter, shared_inter, top_k, nullptr);
    });
    const float ms_moe_pq = time_ms(10, [&] {
      launch_moe_nvfp4_prefill_mxf4_prequant(dxq.ptr, dxs.ptr, dxsc.ptr, dx.ptr, dpicks.ptr, dwts.ptr, tb, sh_g, sh_u,
                                             sh_d, sh_eg, dout.ptr, ws.ptr, rows, hidden, inter, shared_inter, top_k,
                                             nullptr);
    });
    std::printf("  MoE [rows=2048, H=2048, I=512, sh=512, top_k=8, E=256]: full=%.3f ms, prequant=%.3f ms (40L=%.1f ms)\n",
                ms_moe, ms_moe_pq, ms_moe_pq * 40.0f);
  }

  // 3. Tiny-N linear vs launch_gemv (BF16): hc.inject (N=4, K=256), shared_gate (N=1, K=2048), gdn.in_a (N=32, K=2048).
  const int tiny_cases[][3] = {{2048, 4, 256}, {2048, 1, 2048}, {2048, 32, 2048}};
  for (const auto& tc : tiny_cases) {
    const int M = tc[0], N = tc[1], K = tc[2];
    DevBuf<uint16_t> dx(size_t(M) * K), dw(size_t(N) * K), dy(size_t(M) * N);
    dx.upload(rand_bf16(rng, size_t(M) * K, -1.0, 1.0));
    dw.upload(rand_bf16(rng, size_t(N) * K, -0.5, 0.5));
    Weight w{WeightFormat::BF16, dw.ptr, nullptr, 1.0f, nullptr};
    const float ms_tiny = time_ms(20, [&] { launch_prefill_tiny_linear(w, dx.ptr, dy.ptr, M, N, K, nullptr); });
    const float ms_gemv = time_ms(20, [&] { launch_gemv(w, dx.ptr, dy.ptr, nullptr, M, N, K, nullptr); });
    std::printf("  Tiny BF16 [M=%d, N=%2d, K=%4d]: tiny=%.3f ms vs gemv=%.3f ms (%.1fx speedup)\n", M, N, K, ms_tiny,
                ms_gemv, ms_gemv / std::max(ms_tiny, 1e-6f));
  }

  CUDA_OK(cudaEventDestroy(ev0));
  CUDA_OK(cudaEventDestroy(ev1));
}

int main() {
  int dev = 0;
  cudaDeviceProp prop{};
  if (cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
    std::printf("Device %d: %s (SM %d.%d, %d SMs)\n", dev, prop.name, prop.major, prop.minor, prop.multiProcessorCount);
  }

  test_quant_bf16_to_nvfp4();
  test_gemm_nvfp4_mxf4();
  test_moe_nvfp4_prefill_mxf4();
  test_mxf4_scale_and_nibble_probe(prop.major);
  test_gdn_prefill_tc();
  test_lm_head_2pass();
  test_spec_verify_sampled();
  test_qsa_fp8();
  test_prefill_tiny_linear();
  bench_prefill_mxf4();

  std::printf("\nSummary: %d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
