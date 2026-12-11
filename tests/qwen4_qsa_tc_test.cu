// Standalone verification & micro-benchmark for Flash-QSA Tensor-Core Prefill kernels
// (include/blackfold/qwen4_qsa_tc.hpp, kernels/cuda/qwen4_qsa_tc.cu).
//
// Build on DGX Spark (sm_121a) or RTX PRO 6000 (sm_120a):
//   nvcc -std=c++20 -O2 -arch=sm_121a -Iinclude -Ikernels/cuda \
//        tests/qwen4_qsa_tc_test.cu kernels/cuda/qwen4_qsa_tc.cu \
//        kernels/cuda/qwen4_prefill_mxf4.cu kernels/cuda/qwen4_gemv.cu \
//        kernels/cuda/qwen4_layers.cu -o qwen4_qsa_tc_test && ./qwen4_qsa_tc_test
#include "blackfold/qwen4_kernels.hpp"
#include "blackfold/qwen4_prefill_kernels.hpp"
#include "blackfold/qwen4_qsa_tc.hpp"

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

#define BF_REQUIRE(cond, ...)                                                    \
  do {                                                                           \
    ++g_checks;                                                                  \
    if (!(cond)) {                                                               \
      ++g_failures;                                                              \
      std::fprintf(stderr, "  FAIL %s:%d: (%s) ", __FILE__, __LINE__, #cond);    \
      std::fprintf(stderr, __VA_ARGS__);                                         \
      std::fputc('\n', stderr);                                                  \
    }                                                                            \
  } while (0)

#define CUDA_OK(expr)                                                            \
  do {                                                                           \
    const cudaError_t e_ = (expr);                                               \
    if (e_ != cudaSuccess) {                                                     \
      std::fprintf(stderr, "FATAL %s:%d: %s -> %s\n", __FILE__, __LINE__, #expr, \
                   cudaGetErrorString(e_));                                      \
      std::exit(2);                                                              \
    }                                                                            \
  } while (0)

#define LAUNCH_OK(expr)                                                          \
  do {                                                                           \
    const int e_ = (expr);                                                       \
    BF_REQUIRE(e_ == 0, "%s returned %d (%s)", #expr, e_,                        \
               cudaGetErrorString(static_cast<cudaError_t>(e_)));                \
    if (e_ != 0) return;                                                         \
  } while (0)

#define SYNC_OK() CUDA_OK(cudaDeviceSynchronize())

// ---------------------------------------------------------------------------------------------
// Host helpers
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
};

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
    if (ptr && count > 0) CUDA_OK(cudaMemset(ptr, 0, count * sizeof(T)));
  }
  void upload(const std::vector<T>& v) {
    if (!v.empty()) CUDA_OK(cudaMemcpy(ptr, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
  }
  std::vector<T> download() const {
    std::vector<T> out(count);
    if (count > 0) CUDA_OK(cudaMemcpy(out.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost));
    return out;
  }
};

static std::vector<uint16_t> rand_bf16(Rng& rng, size_t n, double lo = -1.0, double hi = 1.0) {
  std::vector<uint16_t> v(n);
  for (size_t i = 0; i < n; ++i) v[i] = h_f2bf(static_cast<float>(rng.uni(lo, hi)));
  return v;
}

static std::vector<float> bf16_to_f32(const std::vector<uint16_t>& v) {
  std::vector<float> out(v.size());
  for (size_t i = 0; i < v.size(); ++i) out[i] = h_bf2f(v[i]);
  return out;
}

struct VecStats {
  double cosine = 0.0;
  double max_abs = 0.0;
  double rel_rmse = 0.0;
  int non_finite = 0;
};

static VecStats compare_vec(const std::vector<float>& got, const std::vector<float>& ref) {
  VecStats st{};
  double dot = 0.0, ng = 0.0, nr = 0.0, sq = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    const float a = got[i], b = ref[i];
    if (!std::isfinite(a) || !std::isfinite(b)) {
      ++st.non_finite;
      continue;
    }
    const double d = double(a) - double(b);
    st.max_abs = std::max(st.max_abs, std::abs(d));
    dot += double(a) * double(b);
    ng += double(a) * double(a);
    nr += double(b) * double(b);
    sq += d * d;
  }
  st.cosine = (ng > 0.0 && nr > 0.0) ? (dot / (std::sqrt(ng) * std::sqrt(nr))) : 0.0;
  st.rel_rmse = (nr > 0.0) ? std::sqrt(sq / nr) : std::sqrt(sq);
  return st;
}

static QsaConfig make_qwen4_cfg(int budget = 2048) {
  QsaConfig c{};
  c.heads = 16;
  c.kv_heads = 2;
  c.head_dim = 256;
  c.rotary_dim = 64;
  c.rope_theta = 10000000.0f;
  c.index_heads = 4;
  c.index_head_dim = 128;
  c.budget = budget;
  c.compress_ratio = 4;
  c.eps = 1e-6f;
  c.centered_norm = 1;
  return c;
}

// ---------------------------------------------------------------------------------------------
// Test 1: Dense BF16 KV (rows = 17, 64, 256; pos0 = 0 and pos0 = 128; mRoPE & d_rope_delta)
// ---------------------------------------------------------------------------------------------
static void test_dense_bf16() {
  std::printf("[Test 1] Dense BF16 KV vs launch_qsa_step...\n");
  Rng rng(0x1111222233334444ull);
  const QsaConfig cfg = make_qwen4_cfg(/*budget=*/2048);
  const int max_ctx = 1024;

  const auto h_qnw = rand_bf16(rng, cfg.head_dim, -0.25, 0.25);
  const auto h_knw = rand_bf16(rng, cfg.head_dim, -0.25, 0.25);
  const auto h_iqnw = rand_bf16(rng, cfg.index_head_dim, -0.25, 0.25);
  const auto h_iknw = rand_bf16(rng, cfg.index_head_dim, -0.25, 0.25);
  DevBuf<uint16_t> d_qnw(h_qnw.size()), d_knw(h_knw.size()), d_iqnw(h_iqnw.size()), d_iknw(h_iknw.size());
  d_qnw.upload(h_qnw);
  d_knw.upload(h_knw);
  d_iqnw.upload(h_iqnw);
  d_iknw.upload(h_iknw);

  const int row_cases[] = {17, 64, 256};
  const int pos_cases[] = {0, 128};

  for (int pos0 : pos_cases) {
    for (int rows : row_cases) {
      const size_t kv_elems = size_t(cfg.kv_heads) * max_ctx * cfg.head_dim;
      const size_t ik_elems = size_t(max_ctx) * cfg.index_head_dim;
      DevBuf<uint16_t> kc_ref(kv_elems), vc_ref(kv_elems), ikc_ref(ik_elems);
      DevBuf<uint16_t> kc_tc(kv_elems), vc_tc(kv_elems), ikc_tc(ik_elems);
      kc_ref.zero();
      vc_ref.zero();
      ikc_ref.zero();
      kc_tc.zero();
      vc_tc.zero();
      ikc_tc.zero();

      const size_t ref_ws_bytes = qsa_workspace_bytes(std::max(rows, std::max(pos0, 1)), max_ctx, cfg);
      const size_t tc_ws_bytes = qsa_prefill_tc_workspace_bytes(std::max(rows, std::max(pos0, 1)), max_ctx, cfg);
      DevBuf<uint8_t> ws_ref(ref_ws_bytes), ws_tc(tc_ws_bytes);

      // Pre-populate prefix [0 .. pos0 - 1] identically in both caches.
      if (pos0 > 0) {
        auto p_qg = rand_bf16(rng, size_t(pos0) * cfg.heads * 2 * cfg.head_dim, -1.0, 1.0);
        auto p_k = rand_bf16(rng, size_t(pos0) * cfg.kv_heads * cfg.head_dim, -1.0, 1.0);
        auto p_v = rand_bf16(rng, size_t(pos0) * cfg.kv_heads * cfg.head_dim, -1.0, 1.0);
        auto p_iqk = rand_bf16(rng, size_t(pos0) * (cfg.index_heads + 1) * cfg.index_head_dim, -1.0, 1.0);
        DevBuf<uint16_t> dp_qg(p_qg.size()), dp_k(p_k.size()), dp_v(p_v.size()), dp_iqk(p_iqk.size());
        DevBuf<uint16_t> dp_out(size_t(pos0) * cfg.heads * cfg.head_dim);
        dp_qg.upload(p_qg);
        dp_k.upload(p_k);
        dp_v.upload(p_v);
        dp_iqk.upload(p_iqk);
        LAUNCH_OK(launch_qsa_step(dp_qg.ptr, dp_k.ptr, dp_v.ptr, dp_iqk.ptr, d_qnw.ptr, d_knw.ptr, d_iqnw.ptr,
                                  d_iknw.ptr, kc_ref.ptr, vc_ref.ptr, ikc_ref.ptr, dp_out.ptr, nullptr, nullptr,
                                  ws_ref.ptr, pos0, 0, max_ctx, cfg, nullptr));
        LAUNCH_OK(launch_qsa_prefill_tc(dp_qg.ptr, dp_k.ptr, dp_v.ptr, dp_iqk.ptr, d_qnw.ptr, d_knw.ptr, d_iqnw.ptr,
                                        d_iknw.ptr, kc_tc.ptr, vc_tc.ptr, ikc_tc.ptr, dp_out.ptr, ws_tc.ptr, pos0, 0,
                                        max_ctx, cfg, nullptr));
        SYNC_OK();
      }

      auto h_qg = rand_bf16(rng, size_t(rows) * cfg.heads * 2 * cfg.head_dim, -1.0, 1.0);
      auto h_k = rand_bf16(rng, size_t(rows) * cfg.kv_heads * cfg.head_dim, -1.0, 1.0);
      auto h_v = rand_bf16(rng, size_t(rows) * cfg.kv_heads * cfg.head_dim, -1.0, 1.0);
      auto h_iqk = rand_bf16(rng, size_t(rows) * (cfg.index_heads + 1) * cfg.index_head_dim, -1.0, 1.0);
      DevBuf<uint16_t> d_qg(h_qg.size()), d_k(h_k.size()), d_v(h_v.size()), d_iqk(h_iqk.size());
      d_qg.upload(h_qg);
      d_k.upload(h_k);
      d_v.upload(h_v);
      d_iqk.upload(h_iqk);

      DevBuf<uint16_t> out_ref(size_t(rows) * cfg.heads * cfg.head_dim);
      DevBuf<uint16_t> out_tc(size_t(rows) * cfg.heads * cfg.head_dim);

      // Test mRoPE on (pos0=0, rows=17) and d_rope_delta on (pos0=128, rows=17).
      DevBuf<int32_t> d_mrope((pos0 == 0 && rows == 17) ? size_t(rows) * 3 : 0);
      DevBuf<int32_t> d_delta((pos0 == 128 && rows == 17) ? 1 : 0);
      if (d_mrope.count > 0) {
        std::vector<int32_t> mp(rows * 3);
        for (int r = 0; r < rows; ++r) {
          mp[r * 3 + 0] = r / 4;
          mp[r * 3 + 1] = r % 4;
          mp[r * 3 + 2] = (r * 3) % 7;
        }
        d_mrope.upload(mp);
      }
      if (d_delta.count > 0) {
        d_delta.upload({-19});
      }

      LAUNCH_OK(launch_qsa_step(d_qg.ptr, d_k.ptr, d_v.ptr, d_iqk.ptr, d_qnw.ptr, d_knw.ptr, d_iqnw.ptr, d_iknw.ptr,
                                kc_ref.ptr, vc_ref.ptr, ikc_ref.ptr, out_ref.ptr, nullptr, nullptr, ws_ref.ptr, rows,
                                pos0, max_ctx, cfg, nullptr, d_mrope.ptr, d_delta.ptr));
      LAUNCH_OK(launch_qsa_prefill_tc(d_qg.ptr, d_k.ptr, d_v.ptr, d_iqk.ptr, d_qnw.ptr, d_knw.ptr, d_iqnw.ptr,
                                      d_iknw.ptr, kc_tc.ptr, vc_tc.ptr, ikc_tc.ptr, out_tc.ptr, ws_tc.ptr, rows, pos0,
                                      max_ctx, cfg, nullptr, d_mrope.ptr, d_delta.ptr));
      SYNC_OK();

      // Verify cache appends are bit-identical.
      BF_REQUIRE(kc_tc.download() == kc_ref.download(), "Dense BF16 k_cache mismatch (pos0=%d, rows=%d)", pos0, rows);
      BF_REQUIRE(vc_tc.download() == vc_ref.download(), "Dense BF16 v_cache mismatch (pos0=%d, rows=%d)", pos0, rows);
      BF_REQUIRE(ikc_tc.download() == ikc_ref.download(), "Dense BF16 idx_k_cache mismatch (pos0=%d, rows=%d)", pos0,
                 rows);

      const auto st = compare_vec(bf16_to_f32(out_tc.download()), bf16_to_f32(out_ref.download()));
      std::printf("  pos0=%3d rows=%3d -> cos=%.6f max_abs=%.5f rel_rmse=%.6f\n", pos0, rows, st.cosine, st.max_abs,
                  st.rel_rmse);
      BF_REQUIRE(st.non_finite == 0 && st.cosine > 0.9999 && st.max_abs < 2e-2,
                 "Dense BF16 mismatch (pos0=%d rows=%d): non_finite=%d cos=%.6f max_abs=%.5f", pos0, rows,
                 st.non_finite, st.cosine, st.max_abs);
    }
  }
}

// ---------------------------------------------------------------------------------------------
// Test 2: Dense FP8 KV (rows = 64, 256; pos0 = 0, 128; +-512 outlier channels)
// ---------------------------------------------------------------------------------------------
static void test_dense_fp8() {
  std::printf("[Test 2] Dense FP8 KV (with +-512 outliers) vs launch_qsa_step_fp8...\n");
  Rng rng(0x5555666677778888ull);
  const QsaConfig cfg = make_qwen4_cfg(/*budget=*/2048);
  const int max_ctx = 1024;

  const auto h_qnw = rand_bf16(rng, cfg.head_dim, -0.25, 0.25);
  const auto h_knw = rand_bf16(rng, cfg.head_dim, -0.25, 0.25);
  const auto h_iqnw = rand_bf16(rng, cfg.index_head_dim, -0.25, 0.25);
  const auto h_iknw = rand_bf16(rng, cfg.index_head_dim, -0.25, 0.25);
  DevBuf<uint16_t> d_qnw(h_qnw.size()), d_knw(h_knw.size()), d_iqnw(h_iqnw.size()), d_iknw(h_iknw.size());
  d_qnw.upload(h_qnw);
  d_knw.upload(h_knw);
  d_iqnw.upload(h_iqnw);
  d_iknw.upload(h_iknw);

  auto inject_outliers = [&](std::vector<uint16_t>& buf, int rows, int heads, int dim) {
    for (int r = 0; r < rows; ++r) {
      if ((r % 7) == 0) {
        for (int h = 0; h < heads; ++h) {
          const int ch = (r * 13 + h * 37) % dim;
          const float val = ((r + h) & 1) ? 512.0f : -512.0f;
          buf[(size_t(r) * heads + h) * dim + ch] = h_f2bf(val);
        }
      }
    }
  };

  const int row_cases[] = {64, 256};
  const int pos_cases[] = {0, 128};

  for (int pos0 : pos_cases) {
    for (int rows : row_cases) {
      const size_t kv_elems = size_t(cfg.kv_heads) * max_ctx * cfg.head_dim;
      const size_t sc_elems = size_t(cfg.kv_heads) * max_ctx;
      const size_t ik_elems = size_t(max_ctx) * cfg.index_head_dim;
      DevBuf<uint8_t> kc_ref(kv_elems), vc_ref(kv_elems), kc_tc(kv_elems), vc_tc(kv_elems);
      DevBuf<float> ksc_ref(sc_elems), vsc_ref(sc_elems), ksc_tc(sc_elems), vsc_tc(sc_elems);
      DevBuf<uint16_t> ikc_ref(ik_elems), ikc_tc(ik_elems);
      kc_ref.zero();
      vc_ref.zero();
      kc_tc.zero();
      vc_tc.zero();
      ksc_ref.zero();
      vsc_ref.zero();
      ksc_tc.zero();
      vsc_tc.zero();
      ikc_ref.zero();
      ikc_tc.zero();

      const size_t ref_ws_bytes = qsa_workspace_bytes(std::max(rows, std::max(pos0, 1)), max_ctx, cfg);
      const size_t tc_ws_bytes = qsa_prefill_tc_workspace_bytes(std::max(rows, std::max(pos0, 1)), max_ctx, cfg);
      DevBuf<uint8_t> ws_ref(ref_ws_bytes), ws_tc(tc_ws_bytes);

      if (pos0 > 0) {
        auto p_qg = rand_bf16(rng, size_t(pos0) * cfg.heads * 2 * cfg.head_dim, -1.0, 1.0);
        auto p_k = rand_bf16(rng, size_t(pos0) * cfg.kv_heads * cfg.head_dim, -1.0, 1.0);
        auto p_v = rand_bf16(rng, size_t(pos0) * cfg.kv_heads * cfg.head_dim, -1.0, 1.0);
        auto p_iqk = rand_bf16(rng, size_t(pos0) * (cfg.index_heads + 1) * cfg.index_head_dim, -1.0, 1.0);
        inject_outliers(p_k, pos0, cfg.kv_heads, cfg.head_dim);
        inject_outliers(p_v, pos0, cfg.kv_heads, cfg.head_dim);
        DevBuf<uint16_t> dp_qg(p_qg.size()), dp_k(p_k.size()), dp_v(p_v.size()), dp_iqk(p_iqk.size());
        DevBuf<uint16_t> dp_out(size_t(pos0) * cfg.heads * cfg.head_dim);
        dp_qg.upload(p_qg);
        dp_k.upload(p_k);
        dp_v.upload(p_v);
        dp_iqk.upload(p_iqk);
        LAUNCH_OK(launch_qsa_step_fp8(dp_qg.ptr, dp_k.ptr, dp_v.ptr, dp_iqk.ptr, d_qnw.ptr, d_knw.ptr, d_iqnw.ptr,
                                      d_iknw.ptr, kc_ref.ptr, vc_ref.ptr, ksc_ref.ptr, vsc_ref.ptr, ikc_ref.ptr,
                                      dp_out.ptr, nullptr, nullptr, ws_ref.ptr, pos0, 0, max_ctx, cfg, nullptr));
        LAUNCH_OK(launch_qsa_prefill_tc_fp8(dp_qg.ptr, dp_k.ptr, dp_v.ptr, dp_iqk.ptr, d_qnw.ptr, d_knw.ptr, d_iqnw.ptr,
                                            d_iknw.ptr, kc_tc.ptr, vc_tc.ptr, ksc_tc.ptr, vsc_tc.ptr, ikc_tc.ptr,
                                            dp_out.ptr, ws_tc.ptr, pos0, 0, max_ctx, cfg, nullptr));
        SYNC_OK();
      }

      auto h_qg = rand_bf16(rng, size_t(rows) * cfg.heads * 2 * cfg.head_dim, -1.0, 1.0);
      auto h_k = rand_bf16(rng, size_t(rows) * cfg.kv_heads * cfg.head_dim, -1.0, 1.0);
      auto h_v = rand_bf16(rng, size_t(rows) * cfg.kv_heads * cfg.head_dim, -1.0, 1.0);
      auto h_iqk = rand_bf16(rng, size_t(rows) * (cfg.index_heads + 1) * cfg.index_head_dim, -1.0, 1.0);
      inject_outliers(h_k, rows, cfg.kv_heads, cfg.head_dim);
      inject_outliers(h_v, rows, cfg.kv_heads, cfg.head_dim);

      DevBuf<uint16_t> d_qg(h_qg.size()), d_k(h_k.size()), d_v(h_v.size()), d_iqk(h_iqk.size());
      d_qg.upload(h_qg);
      d_k.upload(h_k);
      d_v.upload(h_v);
      d_iqk.upload(h_iqk);

      DevBuf<uint16_t> out_ref(size_t(rows) * cfg.heads * cfg.head_dim);
      DevBuf<uint16_t> out_tc(size_t(rows) * cfg.heads * cfg.head_dim);

      LAUNCH_OK(launch_qsa_step_fp8(d_qg.ptr, d_k.ptr, d_v.ptr, d_iqk.ptr, d_qnw.ptr, d_knw.ptr, d_iqnw.ptr, d_iknw.ptr,
                                    kc_ref.ptr, vc_ref.ptr, ksc_ref.ptr, vsc_ref.ptr, ikc_ref.ptr, out_ref.ptr, nullptr,
                                    nullptr, ws_ref.ptr, rows, pos0, max_ctx, cfg, nullptr));
      LAUNCH_OK(launch_qsa_prefill_tc_fp8(d_qg.ptr, d_k.ptr, d_v.ptr, d_iqk.ptr, d_qnw.ptr, d_knw.ptr, d_iqnw.ptr,
                                          d_iknw.ptr, kc_tc.ptr, vc_tc.ptr, ksc_tc.ptr, vsc_tc.ptr, ikc_tc.ptr,
                                          out_tc.ptr, ws_tc.ptr, rows, pos0, max_ctx, cfg, nullptr));
      SYNC_OK();

      BF_REQUIRE(kc_tc.download() == kc_ref.download(), "Dense FP8 k_cache mismatch (pos0=%d, rows=%d)", pos0, rows);
      BF_REQUIRE(vc_tc.download() == vc_ref.download(), "Dense FP8 v_cache mismatch (pos0=%d, rows=%d)", pos0, rows);
      BF_REQUIRE(ksc_tc.download() == ksc_ref.download(), "Dense FP8 k_scale mismatch (pos0=%d, rows=%d)", pos0, rows);
      BF_REQUIRE(vsc_tc.download() == vsc_ref.download(), "Dense FP8 v_scale mismatch (pos0=%d, rows=%d)", pos0, rows);
      BF_REQUIRE(ikc_tc.download() == ikc_ref.download(), "Dense FP8 idx_k_cache mismatch (pos0=%d, rows=%d)", pos0,
                 rows);

      const auto st = compare_vec(bf16_to_f32(out_tc.download()), bf16_to_f32(out_ref.download()));
      std::printf("  pos0=%3d rows=%3d -> cos=%.6f max_abs=%.5f rel_rmse=%.6f\n", pos0, rows, st.cosine, st.max_abs,
                  st.rel_rmse);
      BF_REQUIRE(st.non_finite == 0 && st.cosine > 0.999,
                 "Dense FP8 mismatch (pos0=%d rows=%d): non_finite=%d cos=%.6f max_abs=%.5f", pos0, rows,
                 st.non_finite, st.cosine, st.max_abs);
    }
  }
}

// ---------------------------------------------------------------------------------------------
// Test 3: Sparse Union-16 BF16 & FP8 KV with planted needle at pos = 42
// ---------------------------------------------------------------------------------------------
static void test_sparse_union16_needle() {
  std::printf("[Test 3] Sparse Union-16 BF16 & FP8 KV (pos0=1024, rows=128, budget=256, needle@42)...\n");
  Rng rng(0x9999AAAABBBBCCCCull);
  const QsaConfig cfg = make_qwen4_cfg(/*budget=*/256);
  const int pos0 = 1024;
  const int rows = 128;
  const int max_ctx = 2048;
  const int needle_pos = 42;

  // Identity weights (centered_norm=1 -> w=0 gives multiplier 1.0) so planted directions stay clean.
  std::vector<uint16_t> h_qnw(cfg.head_dim, 0), h_knw(cfg.head_dim, 0);
  std::vector<uint16_t> h_iqnw(cfg.index_head_dim, 0), h_iknw(cfg.index_head_dim, 0);
  DevBuf<uint16_t> d_qnw(h_qnw.size()), d_knw(h_knw.size()), d_iqnw(h_iqnw.size()), d_iknw(h_iknw.size());
  d_qnw.upload(h_qnw);
  d_knw.upload(h_knw);
  d_iqnw.upload(h_iqnw);
  d_iknw.upload(h_iknw);

  // Prefix [0 .. 1023]: small random background + planted needle at pos = 42 (block 10, tokens 40..43).
  auto p_qg = rand_bf16(rng, size_t(pos0) * cfg.heads * 2 * cfg.head_dim, -0.3, 0.3);
  auto p_k = rand_bf16(rng, size_t(pos0) * cfg.kv_heads * cfg.head_dim, -0.3, 0.3);
  auto p_v = rand_bf16(rng, size_t(pos0) * cfg.kv_heads * cfg.head_dim, -0.2, 0.2);
  auto p_iqk = rand_bf16(rng, size_t(pos0) * (cfg.index_heads + 1) * cfg.index_head_dim, -0.2, 0.2);

  // Plant needle direction on non-RoPE channels (d >= 64) for K/Q and all channels for idx_k/idx_q,
  // plus a distinct needle value signature in V at pos = 42.
  std::vector<float> needle_v_sig(cfg.head_dim);
  for (int d = 0; d < cfg.head_dim; ++d) needle_v_sig[d] = (d & 1) ? 4.0f : -4.0f;

  // Plant needle_idx_k across block containing needle_pos (tok 40..43) so mean-pooled block 10 is sharp.
  for (int tok = (needle_pos / cfg.compress_ratio) * cfg.compress_ratio;
       tok < (needle_pos / cfg.compress_ratio + 1) * cfg.compress_ratio; ++tok) {
    for (int d = 0; d < cfg.index_head_dim; ++d) {
      const float sign = (d < 64) ? 2.5f : -2.5f;
      p_iqk[(size_t(tok) * (cfg.index_heads + 1) + cfg.index_heads) * cfg.index_head_dim + d] = h_f2bf(sign);
    }
  }
  // Plant needle K and V at exact token pos = 42.
  for (int kvh = 0; kvh < cfg.kv_heads; ++kvh) {
    for (int d = 0; d < cfg.head_dim; ++d) {
      const float kval = (d >= cfg.rotary_dim) ? ((d & 2) ? 3.5f : -3.5f) : 0.0f;
      p_k[(size_t(needle_pos) * cfg.kv_heads + kvh) * cfg.head_dim + d] = h_f2bf(kval);
      p_v[(size_t(needle_pos) * cfg.kv_heads + kvh) * cfg.head_dim + d] = h_f2bf(needle_v_sig[d]);
    }
  }

  // Query chunk [1024 .. 1151]: aligns q_idx with needle block 10 and aligns Q (non-RoPE dims) with needle K.
  auto q_qg = rand_bf16(rng, size_t(rows) * cfg.heads * 2 * cfg.head_dim, -0.3, 0.3);
  auto q_k = rand_bf16(rng, size_t(rows) * cfg.kv_heads * cfg.head_dim, -0.3, 0.3);
  auto q_v = rand_bf16(rng, size_t(rows) * cfg.kv_heads * cfg.head_dim, -0.2, 0.2);
  auto q_iqk = rand_bf16(rng, size_t(rows) * (cfg.index_heads + 1) * cfg.index_head_dim, -0.2, 0.2);

  for (int r = 0; r < rows; ++r) {
    for (int ih = 0; ih < cfg.index_heads; ++ih) {
      for (int d = 0; d < cfg.index_head_dim; ++d) {
        const float sign = (d < 64) ? 2.5f : -2.5f;
        q_iqk[(size_t(r) * (cfg.index_heads + 1) + ih) * cfg.index_head_dim + d] = h_f2bf(sign);
      }
    }
    for (int h = 0; h < cfg.heads; ++h) {
      for (int d = 0; d < cfg.head_dim; ++d) {
        const float qval = (d >= cfg.rotary_dim) ? ((d & 2) ? 3.5f : -3.5f) : 0.0f;
        q_qg[(size_t(r) * cfg.heads + h) * 2 * cfg.head_dim + d] = h_f2bf(qval);
        // Gate = +2.0 so sigmoid(gate) ~ 0.88 (keeps needle signature strong in output).
        q_qg[(size_t(r) * cfg.heads + h) * 2 * cfg.head_dim + cfg.head_dim + d] = h_f2bf(2.0f);
      }
    }
  }

  DevBuf<uint16_t> dp_qg(p_qg.size()), dp_k(p_k.size()), dp_v(p_v.size()), dp_iqk(p_iqk.size());
  dp_qg.upload(p_qg);
  dp_k.upload(p_k);
  dp_v.upload(p_v);
  dp_iqk.upload(p_iqk);
  DevBuf<uint16_t> dq_qg(q_qg.size()), dq_k(q_k.size()), dq_v(q_v.size()), dq_iqk(q_iqk.size());
  dq_qg.upload(q_qg);
  dq_k.upload(q_k);
  dq_v.upload(q_v);
  dq_iqk.upload(q_iqk);

  const size_t kv_elems = size_t(cfg.kv_heads) * max_ctx * cfg.head_dim;
  const size_t sc_elems = size_t(cfg.kv_heads) * max_ctx;
  const size_t ik_elems = size_t(max_ctx) * cfg.index_head_dim;
  const size_t ref_ws_bytes = qsa_workspace_bytes(std::max(pos0, rows), max_ctx, cfg);
  const size_t tc_ws_bytes = qsa_prefill_tc_workspace_bytes(std::max(pos0, rows), max_ctx, cfg);
  DevBuf<uint8_t> ws_ref(ref_ws_bytes), ws_tc(tc_ws_bytes);

  // 3A. Sparse BF16 KV
  {
    DevBuf<uint16_t> kc_ref(kv_elems), vc_ref(kv_elems), ikc_ref(ik_elems);
    DevBuf<uint16_t> kc_tc(kv_elems), vc_tc(kv_elems), ikc_tc(ik_elems);
    kc_ref.zero();
    vc_ref.zero();
    ikc_ref.zero();
    kc_tc.zero();
    vc_tc.zero();
    ikc_tc.zero();
    DevBuf<uint16_t> p_out(size_t(pos0) * cfg.heads * cfg.head_dim);
    DevBuf<uint16_t> out_ref(size_t(rows) * cfg.heads * cfg.head_dim);
    DevBuf<uint16_t> out_tc(size_t(rows) * cfg.heads * cfg.head_dim);

    LAUNCH_OK(launch_qsa_step(dp_qg.ptr, dp_k.ptr, dp_v.ptr, dp_iqk.ptr, d_qnw.ptr, d_knw.ptr, d_iqnw.ptr, d_iknw.ptr,
                              kc_ref.ptr, vc_ref.ptr, ikc_ref.ptr, p_out.ptr, nullptr, nullptr, ws_ref.ptr, pos0, 0,
                              max_ctx, cfg, nullptr));
    LAUNCH_OK(launch_qsa_prefill_tc(dp_qg.ptr, dp_k.ptr, dp_v.ptr, dp_iqk.ptr, d_qnw.ptr, d_knw.ptr, d_iqnw.ptr,
                                    d_iknw.ptr, kc_tc.ptr, vc_tc.ptr, ikc_tc.ptr, p_out.ptr, ws_tc.ptr, pos0, 0,
                                    max_ctx, cfg, nullptr));
    LAUNCH_OK(launch_qsa_step(dq_qg.ptr, dq_k.ptr, dq_v.ptr, dq_iqk.ptr, d_qnw.ptr, d_knw.ptr, d_iqnw.ptr, d_iknw.ptr,
                              kc_ref.ptr, vc_ref.ptr, ikc_ref.ptr, out_ref.ptr, nullptr, nullptr, ws_ref.ptr, rows,
                              pos0, max_ctx, cfg, nullptr));
    LAUNCH_OK(launch_qsa_prefill_tc(dq_qg.ptr, dq_k.ptr, dq_v.ptr, dq_iqk.ptr, d_qnw.ptr, d_knw.ptr, d_iqnw.ptr,
                                    d_iknw.ptr, kc_tc.ptr, vc_tc.ptr, ikc_tc.ptr, out_tc.ptr, ws_tc.ptr, rows, pos0,
                                    max_ctx, cfg, nullptr));
    SYNC_OK();

    const auto f_tc = bf16_to_f32(out_tc.download());
    const auto f_ref = bf16_to_f32(out_ref.download());
    const auto st = compare_vec(f_tc, f_ref);

    // Explicitly verify needle retrieval: first row head 0 should align strongly with needle_v_sig.
    std::vector<float> row0_h0(f_tc.begin(), f_tc.begin() + cfg.head_dim);
    const auto needle_st = compare_vec(row0_h0, needle_v_sig);
    std::printf("  Sparse BF16: cos_vs_ref=%.6f max_abs=%.5f needle_cos=%.6f\n", st.cosine, st.max_abs,
                needle_st.cosine);
    BF_REQUIRE(st.non_finite == 0 && st.cosine > 0.995, "Sparse BF16 mismatch: non_finite=%d cos=%.6f", st.non_finite,
               st.cosine);
    BF_REQUIRE(needle_st.cosine > 0.99, "Sparse BF16 failed to retrieve planted needle@42: needle_cos=%.6f",
               needle_st.cosine);
  }

  // 3B. Sparse FP8 KV
  {
    DevBuf<uint8_t> kc_ref(kv_elems), vc_ref(kv_elems), kc_tc(kv_elems), vc_tc(kv_elems);
    DevBuf<float> ksc_ref(sc_elems), vsc_ref(sc_elems), ksc_tc(sc_elems), vsc_tc(sc_elems);
    DevBuf<uint16_t> ikc_ref(ik_elems), ikc_tc(ik_elems);
    kc_ref.zero();
    vc_ref.zero();
    kc_tc.zero();
    vc_tc.zero();
    ksc_ref.zero();
    vsc_ref.zero();
    ksc_tc.zero();
    vsc_tc.zero();
    ikc_ref.zero();
    ikc_tc.zero();
    DevBuf<uint16_t> p_out(size_t(pos0) * cfg.heads * cfg.head_dim);
    DevBuf<uint16_t> out_ref(size_t(rows) * cfg.heads * cfg.head_dim);
    DevBuf<uint16_t> out_tc(size_t(rows) * cfg.heads * cfg.head_dim);

    LAUNCH_OK(launch_qsa_step_fp8(dp_qg.ptr, dp_k.ptr, dp_v.ptr, dp_iqk.ptr, d_qnw.ptr, d_knw.ptr, d_iqnw.ptr,
                                  d_iknw.ptr, kc_ref.ptr, vc_ref.ptr, ksc_ref.ptr, vsc_ref.ptr, ikc_ref.ptr, p_out.ptr,
                                  nullptr, nullptr, ws_ref.ptr, pos0, 0, max_ctx, cfg, nullptr));
    LAUNCH_OK(launch_qsa_prefill_tc_fp8(dp_qg.ptr, dp_k.ptr, dp_v.ptr, dp_iqk.ptr, d_qnw.ptr, d_knw.ptr, d_iqnw.ptr,
                                        d_iknw.ptr, kc_tc.ptr, vc_tc.ptr, ksc_tc.ptr, vsc_tc.ptr, ikc_tc.ptr, p_out.ptr,
                                        ws_tc.ptr, pos0, 0, max_ctx, cfg, nullptr));
    LAUNCH_OK(launch_qsa_step_fp8(dq_qg.ptr, dq_k.ptr, dq_v.ptr, dq_iqk.ptr, d_qnw.ptr, d_knw.ptr, d_iqnw.ptr,
                                  d_iknw.ptr, kc_ref.ptr, vc_ref.ptr, ksc_ref.ptr, vsc_ref.ptr, ikc_ref.ptr,
                                  out_ref.ptr, nullptr, nullptr, ws_ref.ptr, rows, pos0, max_ctx, cfg, nullptr));
    LAUNCH_OK(launch_qsa_prefill_tc_fp8(dq_qg.ptr, dq_k.ptr, dq_v.ptr, dq_iqk.ptr, d_qnw.ptr, d_knw.ptr, d_iqnw.ptr,
                                        d_iknw.ptr, kc_tc.ptr, vc_tc.ptr, ksc_tc.ptr, vsc_tc.ptr, ikc_tc.ptr,
                                        out_tc.ptr, ws_tc.ptr, rows, pos0, max_ctx, cfg, nullptr));
    SYNC_OK();

    const auto f_tc = bf16_to_f32(out_tc.download());
    const auto f_ref = bf16_to_f32(out_ref.download());
    const auto st = compare_vec(f_tc, f_ref);

    std::vector<float> row0_h0(f_tc.begin(), f_tc.begin() + cfg.head_dim);
    const auto needle_st = compare_vec(row0_h0, needle_v_sig);
    std::printf("  Sparse FP8 : cos_vs_ref=%.6f max_abs=%.5f needle_cos=%.6f\n", st.cosine, st.max_abs,
                needle_st.cosine);
    BF_REQUIRE(st.non_finite == 0 && st.cosine > 0.995, "Sparse FP8 mismatch: non_finite=%d cos=%.6f", st.non_finite,
               st.cosine);
    BF_REQUIRE(needle_st.cosine > 0.99, "Sparse FP8 failed to retrieve planted needle@42: needle_cos=%.6f",
               needle_st.cosine);
  }
}

// ---------------------------------------------------------------------------------------------
// Test 3B: Group straddling budget boundary (pos0 = 248, rows = 32, budget = 256)
//   Group 0 spans pos 248..263 (straddles budget=256), Group 1 spans pos 264..279 (pure sparse).
// ---------------------------------------------------------------------------------------------
static void test_sparse_straddling_budget() {
  std::printf("[Test 3B] Sparse group straddling budget (pos0=248, rows=32, budget=256)...\n");
  Rng rng(0x13572468ACEF0123ull);
  const QsaConfig cfg = make_qwen4_cfg(/*budget=*/256);
  const int pos0 = 248;
  const int rows = 32;
  const int max_ctx = 512;

  const auto h_qnw = rand_bf16(rng, cfg.head_dim, -0.25, 0.25);
  const auto h_knw = rand_bf16(rng, cfg.head_dim, -0.25, 0.25);
  const auto h_iqnw = rand_bf16(rng, cfg.index_head_dim, -0.25, 0.25);
  const auto h_iknw = rand_bf16(rng, cfg.index_head_dim, -0.25, 0.25);
  DevBuf<uint16_t> d_qnw(h_qnw.size()), d_knw(h_knw.size()), d_iqnw(h_iqnw.size()), d_iknw(h_iknw.size());
  d_qnw.upload(h_qnw);
  d_knw.upload(h_knw);
  d_iqnw.upload(h_iqnw);
  d_iknw.upload(h_iknw);

  auto p_qg = rand_bf16(rng, size_t(pos0) * cfg.heads * 2 * cfg.head_dim, -0.8, 0.8);
  auto p_k = rand_bf16(rng, size_t(pos0) * cfg.kv_heads * cfg.head_dim, -0.8, 0.8);
  auto p_v = rand_bf16(rng, size_t(pos0) * cfg.kv_heads * cfg.head_dim, -0.8, 0.8);
  auto p_iqk = rand_bf16(rng, size_t(pos0) * (cfg.index_heads + 1) * cfg.index_head_dim, -0.8, 0.8);

  auto q_qg = rand_bf16(rng, size_t(rows) * cfg.heads * 2 * cfg.head_dim, -0.8, 0.8);
  auto q_k = rand_bf16(rng, size_t(rows) * cfg.kv_heads * cfg.head_dim, -0.8, 0.8);
  auto q_v = rand_bf16(rng, size_t(rows) * cfg.kv_heads * cfg.head_dim, -0.8, 0.8);
  auto q_iqk = rand_bf16(rng, size_t(rows) * (cfg.index_heads + 1) * cfg.index_head_dim, -0.8, 0.8);

  DevBuf<uint16_t> dp_qg(p_qg.size()), dp_k(p_k.size()), dp_v(p_v.size()), dp_iqk(p_iqk.size());
  dp_qg.upload(p_qg);
  dp_k.upload(p_k);
  dp_v.upload(p_v);
  dp_iqk.upload(p_iqk);
  DevBuf<uint16_t> dq_qg(q_qg.size()), dq_k(q_k.size()), dq_v(q_v.size()), dq_iqk(q_iqk.size());
  dq_qg.upload(q_qg);
  dq_k.upload(q_k);
  dq_v.upload(q_v);
  dq_iqk.upload(q_iqk);

  const size_t kv_elems = size_t(cfg.kv_heads) * max_ctx * cfg.head_dim;
  const size_t sc_elems = size_t(cfg.kv_heads) * max_ctx;
  const size_t ik_elems = size_t(max_ctx) * cfg.index_head_dim;
  const size_t ref_ws_bytes = qsa_workspace_bytes(std::max(pos0, rows), max_ctx, cfg);
  const size_t tc_ws_bytes = qsa_prefill_tc_workspace_bytes(std::max(pos0, rows), max_ctx, cfg);
  DevBuf<uint8_t> ws_ref(ref_ws_bytes), ws_tc(tc_ws_bytes);

  // BF16 KV
  {
    DevBuf<uint16_t> kc_ref(kv_elems), vc_ref(kv_elems), ikc_ref(ik_elems);
    DevBuf<uint16_t> kc_tc(kv_elems), vc_tc(kv_elems), ikc_tc(ik_elems);
    kc_ref.zero();
    vc_ref.zero();
    ikc_ref.zero();
    kc_tc.zero();
    vc_tc.zero();
    ikc_tc.zero();
    DevBuf<uint16_t> p_out(size_t(pos0) * cfg.heads * cfg.head_dim);
    DevBuf<uint16_t> out_ref(size_t(rows) * cfg.heads * cfg.head_dim);
    DevBuf<uint16_t> out_tc(size_t(rows) * cfg.heads * cfg.head_dim);

    LAUNCH_OK(launch_qsa_step(dp_qg.ptr, dp_k.ptr, dp_v.ptr, dp_iqk.ptr, d_qnw.ptr, d_knw.ptr, d_iqnw.ptr, d_iknw.ptr,
                              kc_ref.ptr, vc_ref.ptr, ikc_ref.ptr, p_out.ptr, nullptr, nullptr, ws_ref.ptr, pos0, 0,
                              max_ctx, cfg, nullptr));
    LAUNCH_OK(launch_qsa_prefill_tc(dp_qg.ptr, dp_k.ptr, dp_v.ptr, dp_iqk.ptr, d_qnw.ptr, d_knw.ptr, d_iqnw.ptr,
                                    d_iknw.ptr, kc_tc.ptr, vc_tc.ptr, ikc_tc.ptr, p_out.ptr, ws_tc.ptr, pos0, 0,
                                    max_ctx, cfg, nullptr));
    LAUNCH_OK(launch_qsa_step(dq_qg.ptr, dq_k.ptr, dq_v.ptr, dq_iqk.ptr, d_qnw.ptr, d_knw.ptr, d_iqnw.ptr, d_iknw.ptr,
                              kc_ref.ptr, vc_ref.ptr, ikc_ref.ptr, out_ref.ptr, nullptr, nullptr, ws_ref.ptr, rows,
                              pos0, max_ctx, cfg, nullptr));
    LAUNCH_OK(launch_qsa_prefill_tc(dq_qg.ptr, dq_k.ptr, dq_v.ptr, dq_iqk.ptr, d_qnw.ptr, d_knw.ptr, d_iqnw.ptr,
                                    d_iknw.ptr, kc_tc.ptr, vc_tc.ptr, ikc_tc.ptr, out_tc.ptr, ws_tc.ptr, rows, pos0,
                                    max_ctx, cfg, nullptr));
    SYNC_OK();

    BF_REQUIRE(kc_tc.download() == kc_ref.download(), "Straddling BF16 k_cache mismatch");
    BF_REQUIRE(vc_tc.download() == vc_ref.download(), "Straddling BF16 v_cache mismatch");
    BF_REQUIRE(ikc_tc.download() == ikc_ref.download(), "Straddling BF16 idx_k_cache mismatch");

    const auto st = compare_vec(bf16_to_f32(out_tc.download()), bf16_to_f32(out_ref.download()));
    std::printf("  Straddling BF16: cos_vs_ref=%.6f max_abs=%.5f rel_rmse=%.6f\n", st.cosine, st.max_abs, st.rel_rmse);
    BF_REQUIRE(st.non_finite == 0 && st.cosine > 0.96, "Straddling BF16 mismatch: non_finite=%d cos=%.6f",
               st.non_finite, st.cosine);
  }

  // FP8 KV
  {
    DevBuf<uint8_t> kc_ref(kv_elems), vc_ref(kv_elems), kc_tc(kv_elems), vc_tc(kv_elems);
    DevBuf<float> ksc_ref(sc_elems), vsc_ref(sc_elems), ksc_tc(sc_elems), vsc_tc(sc_elems);
    DevBuf<uint16_t> ikc_ref(ik_elems), ikc_tc(ik_elems);
    kc_ref.zero();
    vc_ref.zero();
    kc_tc.zero();
    vc_tc.zero();
    ksc_ref.zero();
    vsc_ref.zero();
    ksc_tc.zero();
    vsc_tc.zero();
    ikc_ref.zero();
    ikc_tc.zero();
    DevBuf<uint16_t> p_out(size_t(pos0) * cfg.heads * cfg.head_dim);
    DevBuf<uint16_t> out_ref(size_t(rows) * cfg.heads * cfg.head_dim);
    DevBuf<uint16_t> out_tc(size_t(rows) * cfg.heads * cfg.head_dim);

    LAUNCH_OK(launch_qsa_step_fp8(dp_qg.ptr, dp_k.ptr, dp_v.ptr, dp_iqk.ptr, d_qnw.ptr, d_knw.ptr, d_iqnw.ptr,
                                  d_iknw.ptr, kc_ref.ptr, vc_ref.ptr, ksc_ref.ptr, vsc_ref.ptr, ikc_ref.ptr, p_out.ptr,
                                  nullptr, nullptr, ws_ref.ptr, pos0, 0, max_ctx, cfg, nullptr));
    LAUNCH_OK(launch_qsa_prefill_tc_fp8(dp_qg.ptr, dp_k.ptr, dp_v.ptr, dp_iqk.ptr, d_qnw.ptr, d_knw.ptr, d_iqnw.ptr,
                                        d_iknw.ptr, kc_tc.ptr, vc_tc.ptr, ksc_tc.ptr, vsc_tc.ptr, ikc_tc.ptr, p_out.ptr,
                                        ws_tc.ptr, pos0, 0, max_ctx, cfg, nullptr));
    LAUNCH_OK(launch_qsa_step_fp8(dq_qg.ptr, dq_k.ptr, dq_v.ptr, dq_iqk.ptr, d_qnw.ptr, d_knw.ptr, d_iqnw.ptr,
                                  d_iknw.ptr, kc_ref.ptr, vc_ref.ptr, ksc_ref.ptr, vsc_ref.ptr, ikc_ref.ptr,
                                  out_ref.ptr, nullptr, nullptr, ws_ref.ptr, rows, pos0, max_ctx, cfg, nullptr));
    LAUNCH_OK(launch_qsa_prefill_tc_fp8(dq_qg.ptr, dq_k.ptr, dq_v.ptr, dq_iqk.ptr, d_qnw.ptr, d_knw.ptr, d_iqnw.ptr,
                                        d_iknw.ptr, kc_tc.ptr, vc_tc.ptr, ksc_tc.ptr, vsc_tc.ptr, ikc_tc.ptr,
                                        out_tc.ptr, ws_tc.ptr, rows, pos0, max_ctx, cfg, nullptr));
    SYNC_OK();

    BF_REQUIRE(kc_tc.download() == kc_ref.download(), "Straddling FP8 k_cache mismatch");
    BF_REQUIRE(vc_tc.download() == vc_ref.download(), "Straddling FP8 v_cache mismatch");
    BF_REQUIRE(ksc_tc.download() == ksc_ref.download(), "Straddling FP8 k_scale mismatch");
    BF_REQUIRE(vsc_tc.download() == vsc_ref.download(), "Straddling FP8 v_scale mismatch");
    BF_REQUIRE(ikc_tc.download() == ikc_ref.download(), "Straddling FP8 idx_k_cache mismatch");

    const auto st = compare_vec(bf16_to_f32(out_tc.download()), bf16_to_f32(out_ref.download()));
    std::printf("  Straddling FP8 : cos_vs_ref=%.6f max_abs=%.5f rel_rmse=%.6f\n", st.cosine, st.max_abs, st.rel_rmse);
    BF_REQUIRE(st.non_finite == 0 && st.cosine > 0.96, "Straddling FP8 mismatch: non_finite=%d cos=%.6f",
               st.non_finite, st.cosine);
  }
}

// ---------------------------------------------------------------------------------------------
// Test 4: Micro-benchmark at real Qwen4 geometry (H=16, KV=2, D=256, IH=4, ID=128, C=4)
// ---------------------------------------------------------------------------------------------
static void bench_qsa_tc() {
  std::printf("[Test 4] Micro-benchmark (Qwen4: H=16, KV=2, D=256, IH=4, ID=128, C=4)...\n");
  Rng rng(0xDEADBEEF12345678ull);
  const QsaConfig cfg = make_qwen4_cfg(/*budget=*/2048);
  const int rows = 2048;
  const int pos0 = 4096;
  const int max_ctx = 8192;

  const size_t ref_ws_bytes = qsa_workspace_bytes(rows, max_ctx, cfg);
  const size_t tc_ws_bytes = qsa_prefill_tc_workspace_bytes(rows, max_ctx, cfg);
  std::printf("  Workspace @ rows=%d max_ctx=%d: scalar=%.2f MiB, tc=%.2f MiB (%.1fx smaller)\n", rows, max_ctx,
              double(ref_ws_bytes) / (1024.0 * 1024.0), double(tc_ws_bytes) / (1024.0 * 1024.0),
              double(ref_ws_bytes) / std::max<double>(1.0, double(tc_ws_bytes)));

  const auto h_qnw = rand_bf16(rng, cfg.head_dim, -0.2, 0.2);
  const auto h_knw = rand_bf16(rng, cfg.head_dim, -0.2, 0.2);
  const auto h_iqnw = rand_bf16(rng, cfg.index_head_dim, -0.2, 0.2);
  const auto h_iknw = rand_bf16(rng, cfg.index_head_dim, -0.2, 0.2);
  DevBuf<uint16_t> d_qnw(h_qnw.size()), d_knw(h_knw.size()), d_iqnw(h_iqnw.size()), d_iknw(h_iknw.size());
  d_qnw.upload(h_qnw);
  d_knw.upload(h_knw);
  d_iqnw.upload(h_iqnw);
  d_iknw.upload(h_iknw);

  auto h_qg = rand_bf16(rng, size_t(rows) * cfg.heads * 2 * cfg.head_dim, -0.5, 0.5);
  auto h_k = rand_bf16(rng, size_t(rows) * cfg.kv_heads * cfg.head_dim, -0.5, 0.5);
  auto h_v = rand_bf16(rng, size_t(rows) * cfg.kv_heads * cfg.head_dim, -0.5, 0.5);
  auto h_iqk = rand_bf16(rng, size_t(rows) * (cfg.index_heads + 1) * cfg.index_head_dim, -0.5, 0.5);
  DevBuf<uint16_t> d_qg(h_qg.size()), d_k(h_k.size()), d_v(h_v.size()), d_iqk(h_iqk.size());
  d_qg.upload(h_qg);
  d_k.upload(h_k);
  d_v.upload(h_v);
  d_iqk.upload(h_iqk);

  const size_t kv_elems = size_t(cfg.kv_heads) * max_ctx * cfg.head_dim;
  const size_t sc_elems = size_t(cfg.kv_heads) * max_ctx;
  const size_t ik_elems = size_t(max_ctx) * cfg.index_head_dim;
  DevBuf<uint16_t> kc_bf(kv_elems), vc_bf(kv_elems), ikc(ik_elems);
  DevBuf<uint8_t> kc_fp8(kv_elems), vc_fp8(kv_elems);
  DevBuf<float> ksc(sc_elems), vsc(sc_elems);
  DevBuf<uint16_t> out(size_t(rows) * cfg.heads * cfg.head_dim);
  DevBuf<uint8_t> ws_ref(ref_ws_bytes), ws_tc(tc_ws_bytes);

  // Fill caches with deterministic values across [0 .. pos0 - 1].
  kc_bf.upload(rand_bf16(rng, kv_elems, -0.5, 0.5));
  vc_bf.upload(rand_bf16(rng, kv_elems, -0.5, 0.5));
  ikc.upload(rand_bf16(rng, ik_elems, -0.5, 0.5));
  CUDA_OK(cudaMemset(kc_fp8.ptr, 0x38, kv_elems));
  CUDA_OK(cudaMemset(vc_fp8.ptr, 0x38, kv_elems));
  std::vector<float> ones_sc(sc_elems, 0.01f);
  ksc.upload(ones_sc);
  vsc.upload(ones_sc);

  cudaEvent_t ev0, ev1;
  CUDA_OK(cudaEventCreate(&ev0));
  CUDA_OK(cudaEventCreate(&ev1));

  auto time_fn = [&](auto fn, int warmup, int iters) -> float {
    for (int i = 0; i < warmup; ++i) fn();
    SYNC_OK();
    CUDA_OK(cudaEventRecord(ev0));
    for (int i = 0; i < iters; ++i) fn();
    CUDA_OK(cudaEventRecord(ev1));
    CUDA_OK(cudaEventSynchronize(ev1));
    float ms = 0.0f;
    CUDA_OK(cudaEventElapsedTime(&ms, ev0, ev1));
    return ms / float(iters);
  };

  // Bench A: Sparse prefill (pos0=4096, rows=2048, budget=2048) BF16 KV
  const float bf_ref_ms = time_fn(
      [&]() {
        launch_qsa_step(d_qg.ptr, d_k.ptr, d_v.ptr, d_iqk.ptr, d_qnw.ptr, d_knw.ptr, d_iqnw.ptr, d_iknw.ptr, kc_bf.ptr,
                        vc_bf.ptr, ikc.ptr, out.ptr, nullptr, nullptr, ws_ref.ptr, rows, pos0, max_ctx, cfg, nullptr);
      },
      1, 3);
  const float bf_tc_ms = time_fn(
      [&]() {
        launch_qsa_prefill_tc(d_qg.ptr, d_k.ptr, d_v.ptr, d_iqk.ptr, d_qnw.ptr, d_knw.ptr, d_iqnw.ptr, d_iknw.ptr,
                              kc_bf.ptr, vc_bf.ptr, ikc.ptr, out.ptr, ws_tc.ptr, rows, pos0, max_ctx, cfg, nullptr);
      },
      2, 10);
  std::printf("  [Sparse pos0=4096 rows=2048 BF16] scalar=%.3f ms  tc=%.3f ms  speedup=%.2fx  (10 layers: %.1f ms)\n",
              bf_ref_ms, bf_tc_ms, bf_ref_ms / std::max(1e-6f, bf_tc_ms), bf_tc_ms * 10.0f);

  // Bench B: Sparse prefill (pos0=4096, rows=2048, budget=2048) FP8 KV
  const float fp8_ref_ms = time_fn(
      [&]() {
        launch_qsa_step_fp8(d_qg.ptr, d_k.ptr, d_v.ptr, d_iqk.ptr, d_qnw.ptr, d_knw.ptr, d_iqnw.ptr, d_iknw.ptr,
                            kc_fp8.ptr, vc_fp8.ptr, ksc.ptr, vsc.ptr, ikc.ptr, out.ptr, nullptr, nullptr, ws_ref.ptr,
                            rows, pos0, max_ctx, cfg, nullptr);
      },
      1, 3);
  const float fp8_tc_ms = time_fn(
      [&]() {
        launch_qsa_prefill_tc_fp8(d_qg.ptr, d_k.ptr, d_v.ptr, d_iqk.ptr, d_qnw.ptr, d_knw.ptr, d_iqnw.ptr, d_iknw.ptr,
                                  kc_fp8.ptr, vc_fp8.ptr, ksc.ptr, vsc.ptr, ikc.ptr, out.ptr, ws_tc.ptr, rows, pos0,
                                  max_ctx, cfg, nullptr);
      },
      2, 10);
  std::printf("  [Sparse pos0=4096 rows=2048 FP8 ] scalar=%.3f ms  tc=%.3f ms  speedup=%.2fx  (10 layers: %.1f ms)\n",
              fp8_ref_ms, fp8_tc_ms, fp8_ref_ms / std::max(1e-6f, fp8_tc_ms), fp8_tc_ms * 10.0f);

  // Bench C: Cold prefill (pos0=0, rows=2048, budget=2048 -> dense causal) BF16 KV
  const float cold_ref_ms = time_fn(
      [&]() {
        launch_qsa_step(d_qg.ptr, d_k.ptr, d_v.ptr, d_iqk.ptr, d_qnw.ptr, d_knw.ptr, d_iqnw.ptr, d_iknw.ptr, kc_bf.ptr,
                        vc_bf.ptr, ikc.ptr, out.ptr, nullptr, nullptr, ws_ref.ptr, rows, 0, max_ctx, cfg, nullptr);
      },
      1, 3);
  const float cold_tc_ms = time_fn(
      [&]() {
        launch_qsa_prefill_tc(d_qg.ptr, d_k.ptr, d_v.ptr, d_iqk.ptr, d_qnw.ptr, d_knw.ptr, d_iqnw.ptr, d_iknw.ptr,
                              kc_bf.ptr, vc_bf.ptr, ikc.ptr, out.ptr, ws_tc.ptr, rows, 0, max_ctx, cfg, nullptr);
      },
      2, 10);
  std::printf("  [Cold   pos0=   0 rows=2048 BF16] scalar=%.3f ms  tc=%.3f ms  speedup=%.2fx  (10 layers: %.1f ms)\n",
              cold_ref_ms, cold_tc_ms, cold_ref_ms / std::max(1e-6f, cold_tc_ms), cold_tc_ms * 10.0f);

  CUDA_OK(cudaEventDestroy(ev0));
  CUDA_OK(cudaEventDestroy(ev1));
}

int main() {
  int dev = 0;
  cudaDeviceProp prop{};
  if (cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
    std::printf("Device %d: %s (SM %d.%d, %d SMs)\n", dev, prop.name, prop.major, prop.minor, prop.multiProcessorCount);
  }

  test_dense_bf16();
  test_dense_fp8();
  test_sparse_union16_needle();
  test_sparse_straddling_budget();
  bench_qsa_tc();

  std::printf("\nSummary: %d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
