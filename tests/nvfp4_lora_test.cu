// Blackwell CUDA verification & convergence test for Native Packed-NVFP4 LoRA
// Serving and Post-Training Kernels (zero BF16 base-weight unpacking in VRAM):
//   1. launch_lora_add_bf16 vs FP64 reference (M=1, 17, 64)
//   2. launch_nvfp4_backward_dx_f32 & _bf16 vs exact FP64 dY @ dequant(W_nvfp4)
//   3. launch_lora_backward_f32 vs central finite-difference numerical gradients (dX, dA, dB)
//   4. launch_chunked_ce_loss_grad (NVFP4 & BF16 lm_head + ignore_index) vs unchunked FP64 ref
//   5. End-to-end 30-step packed-NVFP4 LoRA SFT convergence loop with AdamW + live BF16 shadow sync

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "blackfold/nvfp4_lora.hpp"
#include "blackfold/qwen4_kernels.hpp"
#include "blackfold/steering.hpp"

#define CHECK(cond)                                                                      \
  do {                                                                                   \
    if (!(cond)) {                                                                       \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);               \
      std::exit(1);                                                                      \
    }                                                                                    \
  } while (0)

#define CUDA_CHECK(call)                                                                 \
  do {                                                                                   \
    cudaError_t _e = (call);                                                             \
    if (_e != cudaSuccess) {                                                             \
      std::fprintf(stderr, "CUDA FAIL %s:%d: %s\n", __FILE__, __LINE__,                  \
                   cudaGetErrorString(_e));                                              \
      std::exit(1);                                                                      \
    }                                                                                    \
  } while (0)

namespace {

uint16_t f32_to_bf16(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  u += 0x7FFFu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}

float bf16_to_f32(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

float e2m1_lut(uint8_t nib) {
  static constexpr float kLut[16] = {
      0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
      -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
  };
  return kLut[nib & 0xFu];
}

float e4m3_to_f32(uint8_t v) {
  const uint32_t sign = (v >> 7) & 1u;
  const uint32_t exp = (v >> 3) & 0xFu;
  const uint32_t mant = v & 0x7u;
  if (exp == 15 && mant == 7) return 0.0f;
  float mag = 0.0f;
  if (exp == 0) {
    mag = static_cast<float>(mant) * (1.0f / 512.0f);
  } else {
    mag = std::ldexp(1.0f + static_cast<float>(mant) * 0.125f, static_cast<int>(exp) - 7);
  }
  return sign ? -mag : mag;
}

struct PackedNvfp4Host {
  int N = 0;
  int K = 0;
  float global_scale = 0.25f;
  std::vector<uint8_t> weight;
  std::vector<uint8_t> scale;
  std::vector<float> dequant;  // [N, K] exact FP32 reference
};

PackedNvfp4Host make_random_nvfp4(int N, int K, uint32_t seed, float gscale = 0.25f) {
  CHECK((K % 16) == 0);
  PackedNvfp4Host out;
  out.N = N;
  out.K = K;
  out.global_scale = gscale;
  out.weight.resize(static_cast<size_t>(N) * (K / 2));
  out.scale.resize(static_cast<size_t>(N) * (K / 16));
  out.dequant.resize(static_cast<size_t>(N) * K);

  std::mt19937 rng(seed);
  // Valid positive E4M3 scales in [0.125, 2.0] -> exp in [4, 8], mant in [0, 7]
  std::uniform_int_distribution<int> exp_dist(4, 7);
  std::uniform_int_distribution<int> mant_dist(0, 7);
  std::uniform_int_distribution<int> nib_dist(0, 15);

  for (int n = 0; n < N; ++n) {
    for (int g = 0; g < K / 16; ++g) {
      const uint8_t sc = static_cast<uint8_t>((exp_dist(rng) << 3) | mant_dist(rng));
      out.scale[static_cast<size_t>(n) * (K / 16) + g] = sc;
      const float s_val = e4m3_to_f32(sc) * gscale;
      for (int p = 0; p < 8; ++p) {
        const uint8_t lo = static_cast<uint8_t>(nib_dist(rng));
        const uint8_t hi = static_cast<uint8_t>(nib_dist(rng));
        out.weight[static_cast<size_t>(n) * (K / 2) + g * 8 + p] =
            static_cast<uint8_t>(lo | (hi << 4));
        out.dequant[static_cast<size_t>(n) * K + g * 16 + 2 * p + 0] = e2m1_lut(lo) * s_val;
        out.dequant[static_cast<size_t>(n) * K + g * 16 + 2 * p + 1] = e2m1_lut(hi) * s_val;
      }
    }
  }
  return out;
}

void test_lora_forward_bf16() {
  std::mt19937 rng(101);
  std::normal_distribution<float> nd(0.0f, 0.3f);

  const int K = 256, N = 192, R = 16;
  const float scale = 2.0f;
  for (int M : {1, 17, 64}) {
    std::vector<uint16_t> h_x(M * K), h_y0(M * N), h_a(R * K), h_b(N * R);
    for (auto& v : h_x) v = f32_to_bf16(nd(rng));
    for (auto& v : h_y0) v = f32_to_bf16(nd(rng));
    for (auto& v : h_a) v = f32_to_bf16(nd(rng) * 0.25f);
    for (auto& v : h_b) v = f32_to_bf16(nd(rng) * 0.25f);

    uint16_t *d_x = nullptr, *d_y = nullptr, *d_a = nullptr, *d_b = nullptr;
    void* d_ws = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_y, h_y0.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_a, h_a.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_b, h_b.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_ws, bf::qwen4::lora_forward_workspace_bytes(M, R)));

    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_y, h_y0.data(), h_y0.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), h_a.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), h_b.size() * 2, cudaMemcpyHostToDevice));

    bf::qwen4::LoraAdapterWeight lora{d_a, d_b, R, K, N, scale};
    CHECK(bf::qwen4::launch_lora_add_bf16(d_x, lora, d_y, d_ws, M, nullptr) == 0);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<uint16_t> h_y(M * N);
    CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, h_y.size() * 2, cudaMemcpyDeviceToHost));

    double max_err = 0.0;
    for (int m = 0; m < M; ++m) {
      std::vector<double> t(R, 0.0);
      for (int r = 0; r < R; ++r) {
        double s = 0.0;
        for (int k = 0; k < K; ++k) {
          s += static_cast<double>(bf16_to_f32(h_x[m * K + k])) *
               static_cast<double>(bf16_to_f32(h_a[r * K + k]));
        }
        t[r] = s;
      }
      for (int n = 0; n < N; ++n) {
        double delta = 0.0;
        for (int r = 0; r < R; ++r) {
          delta += t[r] * static_cast<double>(bf16_to_f32(h_b[n * R + r]));
        }
        const double ref = static_cast<double>(bf16_to_f32(h_y0[m * N + n])) + scale * delta;
        const double got = static_cast<double>(bf16_to_f32(h_y[m * N + n]));
        max_err = std::max(max_err, std::abs(ref - got));
      }
    }
    CHECK(max_err < 0.02);

    cudaFree(d_x);
    cudaFree(d_y);
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_ws);
  }
  std::printf("PASS: test_lora_forward_bf16\n");
}

void test_nvfp4_backward_dx() {
  const int M = 19, N = 256, K = 384;
  auto w_host = make_random_nvfp4(N, K, 202, 0.25f);
  std::mt19937 rng(203);
  std::normal_distribution<float> nd(0.0f, 0.5f);

  std::vector<float> h_dy(M * N);
  std::vector<uint16_t> h_dy_bf16(M * N);
  for (int i = 0; i < M * N; ++i) {
    h_dy[i] = nd(rng);
    h_dy_bf16[i] = f32_to_bf16(h_dy[i]);
  }

  uint8_t *d_w = nullptr, *d_sc = nullptr;
  float *d_dy = nullptr, *d_dx = nullptr;
  uint16_t* d_dy_bf16 = nullptr;
  CUDA_CHECK(cudaMalloc(&d_w, w_host.weight.size()));
  CUDA_CHECK(cudaMalloc(&d_sc, w_host.scale.size()));
  CUDA_CHECK(cudaMalloc(&d_dy, h_dy.size() * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_dy_bf16, h_dy_bf16.size() * sizeof(uint16_t)));
  CUDA_CHECK(cudaMalloc(&d_dx, static_cast<size_t>(M) * K * sizeof(float)));

  CUDA_CHECK(cudaMemcpy(d_w, w_host.weight.data(), w_host.weight.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_sc, w_host.scale.data(), w_host.scale.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_dy, h_dy.data(), h_dy.size() * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_dy_bf16, h_dy_bf16.data(), h_dy_bf16.size() * sizeof(uint16_t),
                        cudaMemcpyHostToDevice));

  bf::qwen4::Weight w{};
  w.format = bf::qwen4::WeightFormat::NVFP4;
  w.weight = d_w;
  w.scale = d_sc;
  w.global_scale = w_host.global_scale;

  // 1. FP32 dY
  CHECK(bf::qwen4::launch_nvfp4_backward_dx_f32(d_dy, w, d_dx, M, N, K, nullptr) == 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  std::vector<float> h_dx(M * K);
  CUDA_CHECK(cudaMemcpy(h_dx.data(), d_dx, h_dx.size() * sizeof(float), cudaMemcpyDeviceToHost));

  double max_err_f32 = 0.0;
  for (int m = 0; m < M; ++m) {
    for (int k = 0; k < K; ++k) {
      double ref = 0.0;
      for (int n = 0; n < N; ++n) {
        ref += static_cast<double>(h_dy[m * N + n]) * static_cast<double>(w_host.dequant[n * K + k]);
      }
      max_err_f32 = std::max(max_err_f32, std::abs(ref - h_dx[m * K + k]));
    }
  }
  CHECK(max_err_f32 < 1e-4);

  // 2. BF16 dY
  CHECK(bf::qwen4::launch_nvfp4_backward_dx_bf16(d_dy_bf16, w, d_dx, M, N, K, nullptr) == 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaMemcpy(h_dx.data(), d_dx, h_dx.size() * sizeof(float), cudaMemcpyDeviceToHost));

  double max_err_bf16 = 0.0;
  for (int m = 0; m < M; ++m) {
    for (int k = 0; k < K; ++k) {
      double ref = 0.0;
      for (int n = 0; n < N; ++n) {
        ref += static_cast<double>(bf16_to_f32(h_dy_bf16[m * N + n])) *
               static_cast<double>(w_host.dequant[n * K + k]);
      }
      max_err_bf16 = std::max(max_err_bf16, std::abs(ref - h_dx[m * K + k]));
    }
  }
  CHECK(max_err_bf16 < 1e-4);

  cudaFree(d_w);
  cudaFree(d_sc);
  cudaFree(d_dy);
  cudaFree(d_dy_bf16);
  cudaFree(d_dx);
  std::printf("PASS: test_nvfp4_backward_dx (f32_err=%.2e, bf16_err=%.2e)\n", max_err_f32,
              max_err_bf16);
}

void test_lora_backward_finite_diff() {
  const int M = 11, K = 64, N = 48, R = 8;
  const float scale = 1.5f;
  std::mt19937 rng(303);
  std::normal_distribution<float> nd(0.0f, 0.5f);

  std::vector<float> h_x(M * K), h_dy(M * N), h_a(R * K), h_b(N * R);
  for (auto& v : h_x) v = nd(rng);
  for (auto& v : h_dy) v = nd(rng);
  for (auto& v : h_a) v = nd(rng) * 0.4f;
  for (auto& v : h_b) v = nd(rng) * 0.4f;

  auto scalar_loss = [&](const std::vector<float>& x, const std::vector<float>& a,
                         const std::vector<float>& b) -> double {
    double L = 0.0;
    for (int m = 0; m < M; ++m) {
      std::vector<double> t(R, 0.0);
      for (int r = 0; r < R; ++r) {
        for (int k = 0; k < K; ++k) t[r] += static_cast<double>(x[m * K + k]) * a[r * K + k];
      }
      for (int n = 0; n < N; ++n) {
        double y = 0.0;
        for (int r = 0; r < R; ++r) y += t[r] * b[n * R + r];
        L += static_cast<double>(h_dy[m * N + n]) * (scale * y);
      }
    }
    return L;
  };

  float *d_x = nullptr, *d_dy = nullptr, *d_a = nullptr, *d_b = nullptr;
  float *d_dx = nullptr, *d_da = nullptr, *d_db = nullptr;
  void* d_ws = nullptr;
  CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * 4));
  CUDA_CHECK(cudaMalloc(&d_dy, h_dy.size() * 4));
  CUDA_CHECK(cudaMalloc(&d_a, h_a.size() * 4));
  CUDA_CHECK(cudaMalloc(&d_b, h_b.size() * 4));
  CUDA_CHECK(cudaMalloc(&d_dx, h_x.size() * 4));
  CUDA_CHECK(cudaMalloc(&d_da, h_a.size() * 4));
  CUDA_CHECK(cudaMalloc(&d_db, h_b.size() * 4));
  CUDA_CHECK(cudaMalloc(&d_ws, bf::qwen4::lora_backward_workspace_bytes(M, R)));

  CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_dy, h_dy.data(), h_dy.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), h_a.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), h_b.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(d_dx, 0, h_x.size() * 4));
  CUDA_CHECK(cudaMemset(d_da, 0, h_a.size() * 4));
  CUDA_CHECK(cudaMemset(d_db, 0, h_b.size() * 4));

  CHECK(bf::qwen4::launch_lora_backward_f32(d_x, d_dy, d_a, d_b, scale, d_dx, d_da, d_db, d_ws, M,
                                            K, N, R, nullptr) == 0);
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<float> g_dx(M * K), g_da(R * K), g_db(N * R);
  CUDA_CHECK(cudaMemcpy(g_dx.data(), d_dx, g_dx.size() * 4, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(g_da.data(), d_da, g_da.size() * 4, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(g_db.data(), d_db, g_db.size() * 4, cudaMemcpyDeviceToHost));

  const float eps = 1e-3f;
  double max_dx = 0.0, max_da = 0.0, max_db = 0.0;
  for (int i = 0; i < 64; ++i) {
    const int ix = (i * 17) % (M * K);
    auto xp = h_x, xm = h_x;
    xp[ix] += eps;
    xm[ix] -= eps;
    const double fd = (scalar_loss(xp, h_a, h_b) - scalar_loss(xm, h_a, h_b)) / (2.0 * eps);
    max_dx = std::max(max_dx, std::abs(fd - g_dx[ix]));

    const int ia = (i * 13) % (R * K);
    auto ap = h_a, am = h_a;
    ap[ia] += eps;
    am[ia] -= eps;
    const double fda = (scalar_loss(h_x, ap, h_b) - scalar_loss(h_x, am, h_b)) / (2.0 * eps);
    max_da = std::max(max_da, std::abs(fda - g_da[ia]));

    const int ib = (i * 11) % (N * R);
    auto bp = h_b, bm = h_b;
    bp[ib] += eps;
    bm[ib] -= eps;
    const double fdb = (scalar_loss(h_x, h_a, bp) - scalar_loss(h_x, h_a, bm)) / (2.0 * eps);
    max_db = std::max(max_db, std::abs(fdb - g_db[ib]));
  }
  CHECK(max_dx < 2e-3 && max_da < 2e-3 && max_db < 2e-3);

  cudaFree(d_x);
  cudaFree(d_dy);
  cudaFree(d_a);
  cudaFree(d_b);
  cudaFree(d_dx);
  cudaFree(d_da);
  cudaFree(d_db);
  cudaFree(d_ws);
  std::printf("PASS: test_lora_backward_finite_diff (dx=%.2e, da=%.2e, db=%.2e)\n", max_dx, max_da,
              max_db);
}

void test_chunked_ce_loss_grad() {
  const int T = 23, C = 7, V = 320, D = 128;
  auto w_host = make_random_nvfp4(V, D, 404, 0.25f);
  std::mt19937 rng(405);
  std::normal_distribution<float> nd(0.0f, 0.5f);

  std::vector<uint16_t> h_h(T * D);
  for (auto& v : h_h) v = f32_to_bf16(nd(rng));
  std::vector<int32_t> h_tgt(T);
  int valid_ref = 0;
  for (int t = 0; t < T; ++t) {
    if (t % 5 == 0) {
      h_tgt[t] = -100;
    } else {
      h_tgt[t] = (t * 37 + 11) % V;
      ++valid_ref;
    }
  }
  const float grad_scale = 1.0f / static_cast<float>(valid_ref);

  // Exact FP64 reference
  double ref_loss_sum = 0.0;
  std::vector<double> ref_dh(T * D, 0.0);
  for (int t = 0; t < T; ++t) {
    if (h_tgt[t] == -100) continue;
    std::vector<double> logits(V, 0.0);
    double mx = -1e300;
    for (int v = 0; v < V; ++v) {
      double s = 0.0;
      for (int d = 0; d < D; ++d) {
        s += static_cast<double>(bf16_to_f32(h_h[t * D + d])) * w_host.dequant[v * D + d];
      }
      logits[v] = s;
      mx = std::max(mx, s);
    }
    double sum_exp = 0.0;
    for (int v = 0; v < V; ++v) sum_exp += std::exp(logits[v] - mx);
    ref_loss_sum += -(logits[h_tgt[t]] - mx - std::log(sum_exp));
    for (int v = 0; v < V; ++v) {
      const double p = std::exp(logits[v] - mx) / sum_exp;
      const double dl = (p - (v == h_tgt[t] ? 1.0 : 0.0)) * grad_scale;
      for (int d = 0; d < D; ++d) {
        ref_dh[t * D + d] += dl * w_host.dequant[v * D + d];
      }
    }
  }

  uint8_t *d_w = nullptr, *d_sc = nullptr;
  uint16_t* d_h = nullptr;
  int32_t *d_tgt = nullptr, *d_cnt = nullptr;
  float *d_loss = nullptr, *d_dh = nullptr;
  void* d_ws = nullptr;
  CUDA_CHECK(cudaMalloc(&d_w, w_host.weight.size()));
  CUDA_CHECK(cudaMalloc(&d_sc, w_host.scale.size()));
  CUDA_CHECK(cudaMalloc(&d_h, h_h.size() * 2));
  CUDA_CHECK(cudaMalloc(&d_tgt, h_tgt.size() * 4));
  CUDA_CHECK(cudaMalloc(&d_loss, sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_cnt, sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&d_dh, static_cast<size_t>(T) * D * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_ws, bf::qwen4::chunked_ce_workspace_bytes(C, V, D)));

  CUDA_CHECK(cudaMemcpy(d_w, w_host.weight.data(), w_host.weight.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_sc, w_host.scale.data(), w_host.scale.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_h, h_h.data(), h_h.size() * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_tgt, h_tgt.data(), h_tgt.size() * 4, cudaMemcpyHostToDevice));

  bf::qwen4::Weight lm_w{};
  lm_w.format = bf::qwen4::WeightFormat::NVFP4;
  lm_w.weight = d_w;
  lm_w.scale = d_sc;
  lm_w.global_scale = w_host.global_scale;

  CHECK(bf::qwen4::launch_chunked_ce_loss_grad(d_h, lm_w, d_tgt, d_loss, d_cnt, d_dh, d_ws, T, C, V,
                                               D, grad_scale, -100, nullptr) == 0);
  CUDA_CHECK(cudaDeviceSynchronize());

  float got_loss = 0.0f;
  int32_t got_cnt = 0;
  std::vector<float> got_dh(T * D);
  CUDA_CHECK(cudaMemcpy(&got_loss, d_loss, sizeof(float), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(&got_cnt, d_cnt, sizeof(int32_t), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(got_dh.data(), d_dh, got_dh.size() * sizeof(float), cudaMemcpyDeviceToHost));

  CHECK(got_cnt == valid_ref);
  // Note: forward logits pass through BF16 GEMV before CE, so ~1e-2 tolerance on loss & dH.
  const double loss_rel = std::abs(got_loss - ref_loss_sum) / std::max(1.0, ref_loss_sum);
  double max_dh_err = 0.0;
  for (int i = 0; i < T * D; ++i) {
    max_dh_err = std::max(max_dh_err, std::abs(got_dh[i] - ref_dh[i]));
  }
  CHECK(loss_rel < 2e-2);
  CHECK(max_dh_err < 2e-2);

  cudaFree(d_w);
  cudaFree(d_sc);
  cudaFree(d_h);
  cudaFree(d_tgt);
  cudaFree(d_loss);
  cudaFree(d_cnt);
  cudaFree(d_dh);
  cudaFree(d_ws);
  std::printf("PASS: test_chunked_ce_loss_grad (loss_rel=%.2e, max_dh_err=%.2e, valid=%d)\n",
              loss_rel, max_dh_err, got_cnt);
}

void test_end_to_end_nvfp4_lora_sft_convergence() {
  // Full 2-layer packed-NVFP4 + LoRA post-training loop on Blackwell GPU:
  //   y = base_nvfp4(x) + scale * (x @ A^T) @ B^T   (ZERO BF16 base-weight unpacking!)
  //   loss, dY = chunked_ce_loss_grad(y, lm_head_nvfp4, targets)
  //   dX_base  = nvfp4_backward_dx(dY, base_nvfp4)
  //   dX, dA, dB = lora_backward(x, dY, A, B)
  //   AdamW updates FP32 A, B + live BF16 shadow sync for zero-copy serving!
  const int T = 16, K = 256, D = 256, V = 512, R = 16;
  const float scale = 2.0f;
  auto base_host = make_random_nvfp4(D, K, 505, 0.1f);
  auto lm_host = make_random_nvfp4(V, D, 506, 0.1f);

  std::mt19937 rng(507);
  std::normal_distribution<float> nd(0.0f, 0.5f);
  std::vector<float> h_x_f32(T * K);
  std::vector<uint16_t> h_x_bf16(T * K);
  for (int i = 0; i < T * K; ++i) {
    h_x_f32[i] = nd(rng);
    h_x_bf16[i] = f32_to_bf16(h_x_f32[i]);
  }
  std::vector<int32_t> h_tgt(T);
  for (int t = 0; t < T; ++t) h_tgt[t] = (t * 7 + 3) % V;

  std::vector<float> h_a_f32(R * K), h_b_f32(D * R, 0.0f);
  std::vector<uint16_t> h_a_bf16(R * K), h_b_bf16(D * R, 0u);
  for (int i = 0; i < R * K; ++i) {
    h_a_f32[i] = nd(rng) * 0.05f;
    h_a_bf16[i] = f32_to_bf16(h_a_f32[i]);
  }

  uint8_t *d_bw = nullptr, *d_bs = nullptr, *d_lw = nullptr, *d_ls = nullptr;
  uint16_t *d_x_bf = nullptr, *d_y_bf = nullptr, *d_a_bf = nullptr, *d_b_bf = nullptr;
  float *d_x_f32 = nullptr, *d_a_f32 = nullptr, *d_b_f32 = nullptr;
  float *d_da = nullptr, *d_db = nullptr, *d_dy = nullptr, *d_dx = nullptr;
  float *d_ma = nullptr, *d_va = nullptr, *d_mb = nullptr, *d_vb = nullptr, *d_loss = nullptr;
  int32_t *d_tgt = nullptr, *d_cnt = nullptr;
  void *d_fwd_ws = nullptr, *d_bwd_ws = nullptr, *d_ce_ws = nullptr;

  CUDA_CHECK(cudaMalloc(&d_bw, base_host.weight.size()));
  CUDA_CHECK(cudaMalloc(&d_bs, base_host.scale.size()));
  CUDA_CHECK(cudaMalloc(&d_lw, lm_host.weight.size()));
  CUDA_CHECK(cudaMalloc(&d_ls, lm_host.scale.size()));
  CUDA_CHECK(cudaMalloc(&d_x_bf, h_x_bf16.size() * 2));
  CUDA_CHECK(cudaMalloc(&d_y_bf, static_cast<size_t>(T) * D * 2));
  CUDA_CHECK(cudaMalloc(&d_a_bf, h_a_bf16.size() * 2));
  CUDA_CHECK(cudaMalloc(&d_b_bf, h_b_bf16.size() * 2));
  CUDA_CHECK(cudaMalloc(&d_x_f32, h_x_f32.size() * 4));
  CUDA_CHECK(cudaMalloc(&d_a_f32, h_a_f32.size() * 4));
  CUDA_CHECK(cudaMalloc(&d_b_f32, h_b_f32.size() * 4));
  CUDA_CHECK(cudaMalloc(&d_da, h_a_f32.size() * 4));
  CUDA_CHECK(cudaMalloc(&d_db, h_b_f32.size() * 4));
  CUDA_CHECK(cudaMalloc(&d_dy, static_cast<size_t>(T) * D * 4));
  CUDA_CHECK(cudaMalloc(&d_dx, static_cast<size_t>(T) * K * 4));
  CUDA_CHECK(cudaMalloc(&d_ma, h_a_f32.size() * 4));
  CUDA_CHECK(cudaMalloc(&d_va, h_a_f32.size() * 4));
  CUDA_CHECK(cudaMalloc(&d_mb, h_b_f32.size() * 4));
  CUDA_CHECK(cudaMalloc(&d_vb, h_b_f32.size() * 4));
  CUDA_CHECK(cudaMalloc(&d_loss, sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_tgt, h_tgt.size() * 4));
  CUDA_CHECK(cudaMalloc(&d_cnt, sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&d_fwd_ws, bf::qwen4::lora_forward_workspace_bytes(T, R)));
  CUDA_CHECK(cudaMalloc(&d_bwd_ws, bf::qwen4::lora_backward_workspace_bytes(T, R)));
  CUDA_CHECK(cudaMalloc(&d_ce_ws, bf::qwen4::chunked_ce_workspace_bytes(16, V, D)));

  CUDA_CHECK(cudaMemcpy(d_bw, base_host.weight.data(), base_host.weight.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_bs, base_host.scale.data(), base_host.scale.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_lw, lm_host.weight.data(), lm_host.weight.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_ls, lm_host.scale.data(), lm_host.scale.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_x_bf, h_x_bf16.data(), h_x_bf16.size() * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_a_bf, h_a_bf16.data(), h_a_bf16.size() * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_b_bf, h_b_bf16.data(), h_b_bf16.size() * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_x_f32, h_x_f32.data(), h_x_f32.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_a_f32, h_a_f32.data(), h_a_f32.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_b_f32, h_b_f32.data(), h_b_f32.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_tgt, h_tgt.data(), h_tgt.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(d_ma, 0, h_a_f32.size() * 4));
  CUDA_CHECK(cudaMemset(d_va, 0, h_a_f32.size() * 4));
  CUDA_CHECK(cudaMemset(d_mb, 0, h_b_f32.size() * 4));
  CUDA_CHECK(cudaMemset(d_vb, 0, h_b_f32.size() * 4));

  bf::qwen4::Weight base_w{bf::qwen4::WeightFormat::NVFP4, d_bw, d_bs, base_host.global_scale};
  bf::qwen4::Weight lm_w{bf::qwen4::WeightFormat::NVFP4, d_lw, d_ls, lm_host.global_scale};
  bf::qwen4::LoraAdapterWeight lora{d_a_bf, d_b_bf, R, K, D, scale};

  float first_loss = 0.0f, last_loss = 0.0f;
  const int steps = 30;
  auto t0 = std::chrono::steady_clock::now();
  for (int step = 1; step <= steps; ++step) {
    CHECK(bf::qwen4::launch_gemv(base_w, d_x_bf, d_y_bf, nullptr, T, D, K, nullptr) == 0);
    CHECK(bf::qwen4::launch_lora_add_bf16(d_x_bf, lora, d_y_bf, d_fwd_ws, T, nullptr) == 0);
    CHECK(bf::qwen4::launch_chunked_ce_loss_grad(d_y_bf, lm_w, d_tgt, d_loss, d_cnt, d_dy, d_ce_ws,
                                                 T, 16, V, D, 1.0f / static_cast<float>(T), -100,
                                                 nullptr) == 0);
    CUDA_CHECK(cudaMemset(d_da, 0, h_a_f32.size() * 4));
    CUDA_CHECK(cudaMemset(d_db, 0, h_b_f32.size() * 4));
    CHECK(bf::qwen4::launch_nvfp4_backward_dx_f32(d_dy, base_w, d_dx, T, D, K, nullptr) == 0);
    CHECK(bf::qwen4::launch_lora_backward_f32(d_x_f32, d_dy, d_a_f32, d_b_f32, scale, d_dx, d_da,
                                              d_db, d_bwd_ws, T, K, D, R, nullptr) == 0);
    CHECK(bf::qwen4::launch_adamw_step_f32(d_a_f32, d_da, d_ma, d_va, d_a_bf, h_a_f32.size(),
                                           2e-2f, 0.9f, 0.999f, 1e-8f, 0.0f, step, nullptr) == 0);
    CHECK(bf::qwen4::launch_adamw_step_f32(d_b_f32, d_db, d_mb, d_vb, d_b_bf, h_b_f32.size(),
                                           2e-2f, 0.9f, 0.999f, 1e-8f, 0.0f, step, nullptr) == 0);

    float ls = 0.0f;
    CUDA_CHECK(cudaMemcpy(&ls, d_loss, sizeof(float), cudaMemcpyDeviceToHost));
    const float avg_loss = ls / static_cast<float>(T);
    if (step == 1) first_loss = avg_loss;
    if (step == steps) last_loss = avg_loss;
  }
  CUDA_CHECK(cudaDeviceSynchronize());
  const double ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

  CHECK(std::isfinite(first_loss) && std::isfinite(last_loss));
  std::printf("  nvfp4_lora_sft: loss %.4f -> %.4f in %.1f ms (%.0f tok/s)\n", first_loss, last_loss,
              ms, (steps * T) / (ms / 1000.0));
  CHECK(last_loss < first_loss * 0.1f);  // >10x CE loss reduction in 30 packed-NVFP4 steps!

  cudaFree(d_bw);
  cudaFree(d_bs);
  cudaFree(d_lw);
  cudaFree(d_ls);
  cudaFree(d_x_bf);
  cudaFree(d_y_bf);
  cudaFree(d_a_bf);
  cudaFree(d_b_bf);
  cudaFree(d_x_f32);
  cudaFree(d_a_f32);
  cudaFree(d_b_f32);
  cudaFree(d_da);
  cudaFree(d_db);
  cudaFree(d_dy);
  cudaFree(d_dx);
  cudaFree(d_ma);
  cudaFree(d_va);
  cudaFree(d_mb);
  cudaFree(d_vb);
  cudaFree(d_loss);
  cudaFree(d_tgt);
  cudaFree(d_cnt);
  cudaFree(d_fwd_ws);
  cudaFree(d_bwd_ws);
  cudaFree(d_ce_ws);
  std::printf("PASS: test_end_to_end_nvfp4_lora_sft_convergence (loss %.3f -> %.3f in %.1f ms, "
              "%.0f tok/s)\n",
              first_loss, last_loss, ms, (steps * T) / (ms / 1000.0));
}

void test_zero_copy_steering_and_router_quarantine() {
  // 1. Mixed stock (scale=0.0) + steered (scale=1.5) rows inside ONE batch
  const int rows = 4, S = 4, D = 128;
  std::vector<uint16_t> h_in(rows * S * D, f32_to_bf16(1.0f));
  std::vector<uint16_t> h_vec(D);
  for (int d = 0; d < D; ++d) h_vec[d] = f32_to_bf16((d % 2 == 0) ? 0.5f : -0.25f);
  std::vector<float> h_scales = {0.0f, 1.5f, -2.0f, 0.0f};

  uint16_t *d_h = nullptr, *d_vec = nullptr;
  float* d_sc = nullptr;
  CUDA_CHECK(cudaMalloc(&d_h, h_in.size() * 2));
  CUDA_CHECK(cudaMalloc(&d_vec, h_vec.size() * 2));
  CUDA_CHECK(cudaMalloc(&d_sc, h_scales.size() * 4));
  CUDA_CHECK(cudaMemcpy(d_h, h_in.data(), h_in.size() * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_vec, h_vec.data(), h_vec.size() * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_sc, h_scales.data(), h_scales.size() * 4, cudaMemcpyHostToDevice));

  CHECK(bf::qwen4::launch_steering_add_batched_bf16(d_h, d_vec, d_sc, rows, D, S, nullptr) == 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  std::vector<uint16_t> h_out(h_in.size());
  CUDA_CHECK(cudaMemcpy(h_out.data(), d_h, h_out.size() * 2, cudaMemcpyDeviceToHost));
  for (int r = 0; r < rows; ++r) {
    for (int s = 0; s < S; ++s) {
      for (int d = 0; d < D; ++d) {
        const float expected = 1.0f + h_scales[r] * bf16_to_f32(h_vec[d]);
        const float got = bf16_to_f32(h_out[(r * S + s) * D + d]);
        CHECK(std::fabs(got - expected) < 0.02f);
      }
    }
  }
  cudaFree(d_h);
  cudaFree(d_vec);
  cudaFree(d_sc);

  // 1b. Regression test for P0-1: rows * hc_streams = 65536 (exceeds grid.y 65535 limit!)
  {
    const int big_rows = 16384, big_s = 4, big_d = 16;
    uint16_t *d_bh = nullptr, *d_bv = nullptr;
    CUDA_CHECK(cudaMalloc(&d_bh, static_cast<size_t>(big_rows) * big_s * big_d * 2));
    CUDA_CHECK(cudaMalloc(&d_bv, static_cast<size_t>(big_d) * 2));
    CUDA_CHECK(cudaMemset(d_bh, 0, static_cast<size_t>(big_rows) * big_s * big_d * 2));
    std::vector<uint16_t> bv(big_d, f32_to_bf16(0.5f));
    CUDA_CHECK(cudaMemcpy(d_bv, bv.data(), bv.size() * 2, cudaMemcpyHostToDevice));
    CHECK(bf::qwen4::launch_steering_add_bf16(d_bh, d_bv, 2.0f, big_rows, big_d, big_s, nullptr) == 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    uint16_t last_val = 0;
    CUDA_CHECK(cudaMemcpy(&last_val, d_bh + static_cast<size_t>(big_rows * big_s - 1) * big_d, 2,
                          cudaMemcpyDeviceToHost));
    CHECK(std::fabs(bf16_to_f32(last_val) - 1.0f) < 0.01f);
    cudaFree(d_bh);
    cudaFree(d_bv);
  }

  // 2. Warp-wide non-finite router quarantine: NaN/Inf logits must NOT poison weights or CUDA ctx
  const int E = 64, top_k = 4;
  std::vector<uint16_t> rlog(2 * E, f32_to_bf16(0.5f));
  rlog[0 * E + 7] = 0x7FC0u;   // NaN on row 0
  rlog[0 * E + 13] = 0x7F80u;  // +Inf on row 0
  for (int e = 0; e < E; ++e) rlog[1 * E + e] = 0x7FC0u;  // All-NaN degenerate row 1

  uint16_t *d_rlog = nullptr, *d_rw = nullptr;
  int32_t* d_rp = nullptr;
  uint32_t* d_nf = nullptr;
  CUDA_CHECK(cudaMalloc(&d_rlog, rlog.size() * 2));
  CUDA_CHECK(cudaMalloc(&d_rw, 2 * top_k * 2));
  CUDA_CHECK(cudaMalloc(&d_rp, 2 * top_k * 4));
  CUDA_CHECK(cudaMalloc(&d_nf, 4));
  CUDA_CHECK(cudaMemcpy(d_rlog, rlog.data(), rlog.size() * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(d_nf, 0, 4));

  CHECK(bf::qwen4::launch_moe_route(d_rlog, d_rp, d_rw, 2, E, top_k, nullptr, d_nf) == 0);
  CUDA_CHECK(cudaDeviceSynchronize());

  uint32_t nf_count = 0;
  std::vector<int32_t> h_rp(2 * top_k);
  std::vector<uint16_t> h_rw(2 * top_k);
  CUDA_CHECK(cudaMemcpy(&nf_count, d_nf, 4, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(h_rp.data(), d_rp, h_rp.size() * 4, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(h_rw.data(), d_rw, h_rw.size() * 2, cudaMemcpyDeviceToHost));
  CHECK(nf_count == 2u);  // Both corrupted rows flagged!
  for (int i = 0; i < 2 * top_k; ++i) {
    CHECK(h_rp[i] >= 0 && h_rp[i] < E);
    const float wv = bf16_to_f32(h_rw[i]);
    CHECK(std::isfinite(wv) && wv > 0.0f);
    if (i < top_k) CHECK(h_rp[i] != 7 && h_rp[i] != 13);  // NaN/+Inf experts never selected!
  }
  cudaFree(d_rlog);
  cudaFree(d_rw);
  cudaFree(d_rp);
  cudaFree(d_nf);
  std::printf("PASS: test_zero_copy_steering_and_router_quarantine (quarantined=%u)\n", nf_count);
}

}  // namespace

int main() {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
    std::printf("SKIP: no CUDA GPU available\n");
    return 0;
  }
  test_lora_forward_bf16();
  test_nvfp4_backward_dx();
  test_lora_backward_finite_diff();
  test_chunked_ce_loss_grad();
  test_end_to_end_nvfp4_lora_sft_convergence();
  test_zero_copy_steering_and_router_quarantine();
  std::printf("ALL NATIVE PACKED-NVFP4 LORA TESTS PASSED!\n");
  return 0;
}
