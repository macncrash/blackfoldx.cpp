// Unit test verifying Inkling-2 BF_NF3_G32 (format=2) MoE decode & prompt kernels
// and Q8_ROW online attention kernels against exact FP32 CPU reference.
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "blackfold/inkling2_kernels.hpp"

namespace {

static constexpr float kNf3Val[8] = {
    0.095f, 0.320f, 0.600f, 1.000f, -0.095f, -0.320f, -0.600f, -1.000f};

float e4m3_to_f32(uint8_t n) {
  const float s = (n & 128) ? -1.0f : 1.0f;
  const int e = (n >> 3) & 15;
  const int m = n & 7;
  if (e == 15 && m == 7) return 0.0f;
  if (e == 0) return s * static_cast<float>(m) * (1.0f / 512.0f);
  return s * (1.0f + static_cast<float>(m) * 0.125f) * std::ldexp(1.0f, e - 7);
}

float round_bf16(float x) {
  __nv_bfloat16 b = __float2bfloat16_rn(x);
  return __bfloat162float(b);
}

void pack32(const uint8_t c[32], uint8_t out[12]) {
  for (int q = 0; q < 4; ++q) {
    const uint8_t* p = c + q * 8;
    const uint32_t w = static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 3) |
                       (static_cast<uint32_t>(p[2]) << 6) | (static_cast<uint32_t>(p[3]) << 9) |
                       (static_cast<uint32_t>(p[4]) << 12) | (static_cast<uint32_t>(p[5]) << 15) |
                       (static_cast<uint32_t>(p[6]) << 18) | (static_cast<uint32_t>(p[7]) << 21);
    out[q * 3 + 0] = static_cast<uint8_t>(w & 0xFFu);
    out[q * 3 + 1] = static_cast<uint8_t>((w >> 8) & 0xFFu);
    out[q * 3 + 2] = static_cast<uint8_t>((w >> 16) & 0xFFu);
  }
}

bool test_nf3_moe(uint32_t rows) {
  constexpr uint32_t E = 4;
  constexpr uint32_t slots = 2;
  constexpr uint32_t H = 256;
  constexpr uint32_t I = 128;
  constexpr float gate_cap = 4.0f;
  constexpr float up_cap = 25.0f;
  constexpr float den = 448.0f;

  std::mt19937 rng(rows + 1337u);
  std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
  std::uniform_int_distribution<int> cdist(0, 7);
  std::uniform_int_distribution<int> sdist(40, 100);

  // Inputs X [rows, H] BF16
  std::vector<__nv_bfloat16> h_x(rows * H);
  std::vector<float> h_xf(rows * H);
  for (size_t i = 0; i < h_x.size(); ++i) {
    h_x[i] = __float2bfloat16_rn(dist(rng));
    h_xf[i] = __bfloat162float(h_x[i]);
  }

  // Routing picks [rows, slots] and weights [rows, slots]
  std::vector<int32_t> h_pick(rows * slots);
  std::vector<float> h_wts(rows * slots);
  for (uint32_t r = 0; r < rows; ++r) {
    h_pick[r * slots + 0] = static_cast<int32_t>(r % E);
    h_pick[r * slots + 1] = static_cast<int32_t>((r + 1u) % E);
    h_wts[r * slots + 0] = 0.6f;
    h_wts[r * slots + 1] = 0.4f;
  }

  auto make_nf3 = [&](uint32_t N, uint32_t K, std::vector<uint8_t>& codes,
                      std::vector<uint8_t>& scales, std::vector<float>& amax,
                      std::vector<float>& ref_f32) {
    codes.resize(static_cast<size_t>(E) * N * ((K * 3u) / 8u));
    scales.resize(static_cast<size_t>(E) * N * (K / 32u));
    amax.resize(E);
    ref_f32.resize(static_cast<size_t>(E) * N * K);
    for (uint32_t e = 0; e < E; ++e) {
      amax[e] = 0.25f + 0.1f * static_cast<float>(e);
      const float outer = round_bf16(amax[e]) / round_bf16(den);
      for (uint32_t n = 0; n < N; ++n) {
        for (uint32_t g = 0; g < K / 32u; ++g) {
          const uint8_t sb = static_cast<uint8_t>(sdist(rng));
          scales[(e * N + n) * (K / 32u) + g] = sb;
          const float sc = e4m3_to_f32(sb) * outer;
          uint8_t c32[32];
          for (int j = 0; j < 32; ++j) {
            c32[j] = static_cast<uint8_t>(cdist(rng));
            ref_f32[((e * N + n) * K) + g * 32u + j] = round_bf16(kNf3Val[c32[j]] * sc);
          }
          pack32(c32, &codes[(e * N + n) * ((K * 3u) / 8u) + g * 12u]);
        }
      }
    }
  };

  std::vector<uint8_t> w13_c, w13_s, w2_c, w2_s;
  std::vector<float> w13_am, w2_am, w13_ref, w2_ref;
  make_nf3(2u * I, H, w13_c, w13_s, w13_am, w13_ref);
  make_nf3(H, I, w2_c, w2_s, w2_am, w2_ref);

  // CPU reference
  std::vector<float> ref_out(rows * H, 0.0f);
  for (uint32_t r = 0; r < rows; ++r) {
    for (uint32_t s = 0; s < slots; ++s) {
      const uint32_t e = static_cast<uint32_t>(h_pick[r * slots + s]);
      std::vector<float> act(I, 0.0f);
      for (uint32_t j = 0; j < I; ++j) {
        float gdot = 0.0f, udot = 0.0f;
        for (uint32_t k = 0; k < H; ++k) {
          gdot += h_xf[r * H + k] * w13_ref[(e * 2u * I + 2u * j) * H + k];
          udot += h_xf[r * H + k] * w13_ref[(e * 2u * I + 2u * j + 1u) * H + k];
        }
        gdot = round_bf16(gdot);
        udot = round_bf16(udot);
        const float g = gate_cap * std::tanh(gdot / gate_cap);
        const float u = up_cap * std::tanh(udot / up_cap);
        const float sig = 1.0f / (1.0f + std::exp(-gdot));
        act[j] = round_bf16(g * sig * u);
      }
      for (uint32_t h = 0; h < H; ++h) {
        float ddot = 0.0f;
        for (uint32_t j = 0; j < I; ++j) {
          ddot += act[j] * w2_ref[(e * H + h) * I + j];
        }
        ref_out[r * H + h] += h_wts[r * slots + s] * round_bf16(ddot);
      }
    }
  }

  // GPU execution
  void *d_x = nullptr, *d_pick = nullptr, *d_wts = nullptr, *d_out = nullptr, *d_scr = nullptr;
  void *d_w13c = nullptr, *d_w13s = nullptr, *d_w13a = nullptr, *d_w2c = nullptr, *d_w2s = nullptr,
       *d_w2a = nullptr, *d_den = nullptr;
  auto alloc_up = [](void** p, const void* src, size_t n) {
    cudaMalloc(p, n);
    if (src) cudaMemcpy(*p, src, n, cudaMemcpyHostToDevice);
  };
  alloc_up(&d_x, h_x.data(), h_x.size() * 2);
  alloc_up(&d_pick, h_pick.data(), h_pick.size() * 4);
  alloc_up(&d_wts, h_wts.data(), h_wts.size() * 4);
  alloc_up(&d_out, nullptr, rows * H * 2);
  alloc_up(&d_scr, nullptr, bf::inkling2::modelopt_scratch_bytes(rows, slots, H, I));
  alloc_up(&d_w13c, w13_c.data(), w13_c.size());
  alloc_up(&d_w13s, w13_s.data(), w13_s.size());
  alloc_up(&d_w13a, w13_am.data(), w13_am.size() * 4);
  alloc_up(&d_w2c, w2_c.data(), w2_c.size());
  alloc_up(&d_w2s, w2_s.data(), w2_s.size());
  alloc_up(&d_w2a, w2_am.data(), w2_am.size() * 4);
  alloc_up(&d_den, &den, 4);

  bf::inkling2::ModeloptWeightPod w13{}, w2{};
  w13.codes = reinterpret_cast<uint64_t>(d_w13c);
  w13.scales = reinterpret_cast<uint64_t>(d_w13s);
  w13.amax = reinterpret_cast<uint64_t>(d_w13a);
  w13.den = reinterpret_cast<uint64_t>(d_den);
  w13.experts = E; w13.n = 2 * I; w13.k = H; w13.group = 32; w13.format = 2;

  w2.codes = reinterpret_cast<uint64_t>(d_w2c);
  w2.scales = reinterpret_cast<uint64_t>(d_w2s);
  w2.amax = reinterpret_cast<uint64_t>(d_w2a);
  w2.den = reinterpret_cast<uint64_t>(d_den);
  w2.experts = E; w2.n = H; w2.k = I; w2.group = 32; w2.format = 2;

  bf::inkling2::launch_modelopt_moe(
      w13, w2, reinterpret_cast<uint64_t>(d_x), H, reinterpret_cast<uint64_t>(d_pick),
      reinterpret_cast<uint64_t>(d_wts), reinterpret_cast<uint64_t>(d_out),
      reinterpret_cast<uint64_t>(d_scr), rows, slots, E, H, I, gate_cap, up_cap, 64, nullptr);
  cudaDeviceSynchronize();

  std::vector<__nv_bfloat16> h_out(rows * H);
  cudaMemcpy(h_out.data(), d_out, h_out.size() * 2, cudaMemcpyDeviceToHost);

  double max_abs = 0.0, sig = 0.0, err = 0.0;
  for (size_t i = 0; i < h_out.size(); ++i) {
    const double a = ref_out[i];
    const double b = __bfloat162float(h_out[i]);
    max_abs = std::max(max_abs, std::fabs(a - b));
    sig += a * a;
    err += (a - b) * (a - b);
  }
  const double sqnr = 10.0 * std::log10(sig / (err + 1e-30));
  std::printf("NF3_G32 MoE (rows=%u): max_abs=%.5f, SQNR=%.2f dB\n", rows, max_abs, sqnr);

  cudaFree(d_x); cudaFree(d_pick); cudaFree(d_wts); cudaFree(d_out); cudaFree(d_scr);
  cudaFree(d_w13c); cudaFree(d_w13s); cudaFree(d_w13a); cudaFree(d_w2c); cudaFree(d_w2s);
  cudaFree(d_w2a); cudaFree(d_den);
  return sqnr > 40.0 && max_abs < 0.05;
}

bool test_q8_row() {
  constexpr uint32_t N = 256, K = 512;
  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  std::vector<__nv_bfloat16> h_x(K), h_w(N * K);
  for (auto& v : h_x) v = __float2bfloat16_rn(dist(rng));
  for (auto& v : h_w) v = __float2bfloat16_rn(dist(rng));

  void *d_x = nullptr, *d_w = nullptr, *d_q = nullptr, *d_sc = nullptr, *d_dq = nullptr, *d_out = nullptr;
  cudaMalloc(&d_x, K * 2); cudaMemcpy(d_x, h_x.data(), K * 2, cudaMemcpyHostToDevice);
  cudaMalloc(&d_w, N * K * 2); cudaMemcpy(d_w, h_w.data(), N * K * 2, cudaMemcpyHostToDevice);
  cudaMalloc(&d_q, N * K);
  cudaMalloc(&d_sc, N * 4);
  cudaMalloc(&d_dq, N * K * 2);
  cudaMalloc(&d_out, N * 2);

  bf::inkling2::launch_quantize_q8_row(reinterpret_cast<uint64_t>(d_w), reinterpret_cast<uint64_t>(d_q),
                                       reinterpret_cast<uint64_t>(d_sc), N, K, nullptr);
  bf::inkling2::launch_dequant_q8_row_to_bf16(reinterpret_cast<uint64_t>(d_q),
                                              reinterpret_cast<uint64_t>(d_sc),
                                              reinterpret_cast<uint64_t>(d_dq), N, K, nullptr);
  bf::inkling2::launch_rowdot_q8_row(reinterpret_cast<uint64_t>(d_x), reinterpret_cast<uint64_t>(d_q),
                                     reinterpret_cast<uint64_t>(d_sc), reinterpret_cast<uint64_t>(d_out),
                                     1, N, K, /*out_bf16=*/true, nullptr);
  cudaDeviceSynchronize();

  std::vector<__nv_bfloat16> h_out(N);
  cudaMemcpy(h_out.data(), d_out, N * 2, cudaMemcpyDeviceToHost);

  double sig = 0.0, err = 0.0;
  for (uint32_t n = 0; n < N; ++n) {
    double ref = 0.0;
    for (uint32_t k = 0; k < K; ++k) {
      ref += __bfloat162float(h_x[k]) * __bfloat162float(h_w[n * K + k]);
    }
    const double got = __bfloat162float(h_out[n]);
    sig += ref * ref;
    err += (ref - got) * (ref - got);
  }
  const double sqnr = 10.0 * std::log10(sig / (err + 1e-30));
  std::printf("Q8_ROW rowdot (rows=1, N=%u, K=%u): SQNR=%.2f dB\n", N, K, sqnr);

  // Also test multi-row TM=6 in FP32 output mode (verify/unembed path)
  const uint32_t MR = 6;
  std::vector<__nv_bfloat16> h_xm(MR * K);
  for (auto& v : h_xm) v = __float2bfloat16_rn(dist(rng));
  void *d_xm = nullptr, *d_out_f32 = nullptr;
  cudaMalloc(&d_xm, MR * K * 2);
  cudaMemcpy(d_xm, h_xm.data(), MR * K * 2, cudaMemcpyHostToDevice);
  cudaMalloc(&d_out_f32, MR * N * 4);
  bf::inkling2::launch_rowdot_q8_row(reinterpret_cast<uint64_t>(d_xm), reinterpret_cast<uint64_t>(d_q),
                                     reinterpret_cast<uint64_t>(d_sc), reinterpret_cast<uint64_t>(d_out_f32),
                                     MR, N, K, /*out_bf16=*/false, nullptr);
  cudaDeviceSynchronize();
  std::vector<float> h_out_f32(MR * N);
  cudaMemcpy(h_out_f32.data(), d_out_f32, MR * N * 4, cudaMemcpyDeviceToHost);
  double sig_m = 0.0, err_m = 0.0;
  for (uint32_t r = 0; r < MR; ++r) {
    for (uint32_t n = 0; n < N; ++n) {
      double ref = 0.0;
      for (uint32_t k = 0; k < K; ++k) {
        ref += __bfloat162float(h_xm[r * K + k]) * __bfloat162float(h_w[n * K + k]);
      }
      const double got = h_out_f32[r * N + n];
      sig_m += ref * ref;
      err_m += (ref - got) * (ref - got);
    }
  }
  const double sqnr_m = 10.0 * std::log10(sig_m / (err_m + 1e-30));
  std::printf("Q8_ROW rowdot (rows=%u, FP32, N=%u, K=%u): SQNR=%.2f dB\n", MR, N, K, sqnr_m);
  cudaFree(d_xm); cudaFree(d_out_f32);
  cudaFree(d_x); cudaFree(d_w); cudaFree(d_q); cudaFree(d_sc); cudaFree(d_dq); cudaFree(d_out);
  return sqnr > 40.0 && sqnr_m > 40.0;
}

}  // namespace

int main() {
  bool ok = true;
  ok &= test_nf3_moe(1);   // decode path
  ok &= test_nf3_moe(4);   // small verify path
  ok &= test_nf3_moe(48);  // prompt path (listed = rows >= 32)
  ok &= test_q8_row();
  if (!ok) {
    std::fprintf(stderr, "FAIL\n");
    return 1;
  }
  std::printf("ALL INKLING2 NF3_G32 & Q8_ROW KERNEL TESTS PASS\n");
  return 0;
}
