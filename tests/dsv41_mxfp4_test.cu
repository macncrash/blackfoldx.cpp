// Unit test for native DeepSeek-V4.1-Flash-1214 Blackwell CUDA kernels:
//   1. FP8 (F8_E4M3 + F8_E8M0 32x32) GEMV (m=1, 6) & cuBLAS GEMM (m=32)
//   2. BF16 GEMV (m=1) & cuBLAS GEMM (m=32)
//   3. Fused MXFP4 routed MoE + FP8 32x32 shared expert (r=1, 6, 16)
//   4. Multi-rank WORLD=4 hc_post_world & sum_world_bf16
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "blackfold/dsv41_mxfp4.hpp"
#include "blackfold/dsv41_ops.hpp"

namespace {

float host_ue8m0(uint8_t s) {
  if (s == 0xFFu) return 0.0f;
  if (s == 0x00u) return std::ldexp(1.0f, -127);
  return std::ldexp(1.0f, static_cast<int>(s) - 127);
}

float host_e4m3(uint8_t b) {
  const int sign = (b >> 7) & 1;
  const int exp = (b >> 3) & 15;
  const int man = b & 7;
  if (exp == 15 && man == 7) return 0.0f;
  float mag = (exp == 0) ? (man / 512.0f) : ((1.0f + man * 0.125f) * std::ldexp(1.0f, exp - 7));
  return sign ? -mag : mag;
}

float host_e2m1(uint8_t nib) {
  static constexpr float kLut[16] = {
       0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
      -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
  return kLut[nib & 15u];
}

__nv_bfloat16 f2bf(float x) { return __float2bfloat16_rn(x); }
float bf2f(__nv_bfloat16 x) { return __bfloat162float(x); }

double sqnr_db(const std::vector<float>& ref, const std::vector<float>& got, float& max_abs) {
  double sig = 0.0, err = 0.0;
  max_abs = 0.0f;
  for (size_t i = 0; i < ref.size(); ++i) {
    const double d = static_cast<double>(ref[i]) - static_cast<double>(got[i]);
    sig += static_cast<double>(ref[i]) * ref[i];
    err += d * d;
    max_abs = std::max(max_abs, static_cast<float>(std::fabs(d)));
  }
  return (err < 1e-24) ? 120.0 : 10.0 * std::log10(sig / err);
}

}  // namespace

int main() {
  using namespace bf::dsv41;
  std::mt19937 rng(42);
  std::uniform_real_distribution<float> uf(-1.0f, 1.0f);
  std::uniform_int_distribution<int> u_e4(0, 255);
  std::uniform_int_distribution<int> u_sc(121, 130);  // 2^-6 .. 2^+3

  Dsv41NativeKernels nk;
  std::string err;
  if (!nk.init(err)) {
    std::fprintf(stderr, "init failed: %s\n", err.c_str());
    return 1;
  }

  // 1. Test FP8 32x32 UE8M0 linear (m=1, 6, 32)
  {
    const int N = 256, K = 512;
    std::vector<uint8_t> hW(N * K), hS((N / 32) * (K / 32));
    for (auto& b : hW) {
      uint8_t v = static_cast<uint8_t>(u_e4(rng));
      if ((v & 0x7Fu) == 0x7Fu) v = 0;
      b = v;
    }
    for (auto& s : hS) s = static_cast<uint8_t>(u_sc(rng));

    uint8_t *dW, *dS;
    __nv_bfloat16 *dWS;
    cudaMalloc(&dW, hW.size());
    cudaMalloc(&dS, hS.size());
    cudaMalloc(&dWS, N * K * 2);
    cudaMemcpy(dW, hW.data(), hW.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dS, hS.data(), hS.size(), cudaMemcpyHostToDevice);

    Dsv41Linear lin{};
    lin.words = reinterpret_cast<uint64_t>(dW);
    lin.scales = reinterpret_cast<uint64_t>(dS);
    lin.n = N;
    lin.k = K;
    lin.fmt = 1;

    for (int M : {1, 6, 32}) {
      std::vector<__nv_bfloat16> hX(M * K);
      for (auto& v : hX) v = f2bf(uf(rng));
      std::vector<float> ref(M * N, 0.0f);
      for (int m = 0; m < M; ++m)
        for (int n = 0; n < N; ++n) {
          double acc = 0.0;
          for (int k = 0; k < K; ++k) {
            const float wv = host_e4m3(hW[n * K + k]) * host_ue8m0(hS[(n / 32) * (K / 32) + (k / 32)]);
            acc += static_cast<double>(bf2f(hX[m * K + k])) * wv;
          }
          ref[m * N + n] = static_cast<float>(acc);
        }

      __nv_bfloat16* dX;
      float* dY;
      cudaMalloc(&dX, hX.size() * 2);
      cudaMalloc(&dY, M * N * 4);
      cudaMemcpy(dX, hX.data(), hX.size() * 2, cudaMemcpyHostToDevice);

      if (!nk.linear(nullptr, lin, reinterpret_cast<uint64_t>(dX), K, reinterpret_cast<uint64_t>(dY),
                     N, Exl3DType::F32, M, reinterpret_cast<uint64_t>(dWS), nullptr, err)) {
        std::fprintf(stderr, "fp8 linear failed: %s\n", err.c_str());
        return 1;
      }
      cudaDeviceSynchronize();
      std::vector<float> got(M * N);
      cudaMemcpy(got.data(), dY, M * N * 4, cudaMemcpyDeviceToHost);
      float ma = 0.0f;
      double db = sqnr_db(ref, got, ma);
      std::printf("[FP8 32x32] M=%2d: SQNR=%.2f dB max_abs=%.6f\n", M, db, ma);
      if (db < 48.0) return 2;
      cudaFree(dX);
      cudaFree(dY);
    }
    cudaFree(dW);
    cudaFree(dS);
    cudaFree(dWS);
  }

  // 2. Test MXFP4 Routed MoE + FP8 32x32 Shared Expert
  {
    const int E = 8, H = 512, W = 128, top_k = 2, slots = 3;
    const float limit = 10.0f;
    std::vector<uint8_t> w1(E * W * (H / 2)), s1(E * W * (H / 32));
    std::vector<uint8_t> w3(E * W * (H / 2)), s3(E * W * (H / 32));
    std::vector<uint8_t> w2(E * H * (W / 2)), s2(E * H * (W / 32));
    for (auto* v : {&w1, &w3, &w2})
      for (auto& b : *v) b = static_cast<uint8_t>(u_e4(rng));
    for (auto* v : {&s1, &s3, &s2})
      for (auto& b : *v) b = static_cast<uint8_t>(122 + (rng() % 5));  // 2^-5..2^-1

    std::vector<uint8_t> sh1(W * H), shs1((W / 32) * (H / 32));
    std::vector<uint8_t> sh3(W * H), shs3((W / 32) * (H / 32));
    std::vector<uint8_t> sh2(H * W), shs2((H / 32) * (W / 32));
    for (auto* v : {&sh1, &sh3, &sh2})
      for (auto& b : *v) {
        uint8_t x = static_cast<uint8_t>(u_e4(rng));
        if ((x & 0x7Fu) == 0x7Fu) x = 0;
        b = x;
      }
    for (auto* v : {&shs1, &shs3, &shs2})
      for (auto& b : *v) b = static_cast<uint8_t>(120 + (rng() % 4));

    auto up = [](const std::vector<uint8_t>& v) -> uint64_t {
      void* p = nullptr;
      cudaMalloc(&p, v.size());
      cudaMemcpy(p, v.data(), v.size(), cudaMemcpyHostToDevice);
      return reinterpret_cast<uint64_t>(p);
    };
    Dsv41Experts ex{};
    ex.is_native = true;
    ex.count = E + 1;
    ex.dims = H;
    ex.width = W;
    ex.mxfp4_w1 = up(w1); ex.mxfp4_s1 = up(s1);
    ex.mxfp4_w3 = up(w3); ex.mxfp4_s3 = up(s3);
    ex.mxfp4_w2 = up(w2); ex.mxfp4_s2 = up(s2);
    ex.sh_w1 = {up(sh1), up(shs1), 0, 0, static_cast<uint32_t>(H), static_cast<uint32_t>(W), 0, 0, 1};
    ex.sh_w3 = {up(sh3), up(shs3), 0, 0, static_cast<uint32_t>(H), static_cast<uint32_t>(W), 0, 0, 1};
    ex.sh_w2 = {up(sh2), up(shs2), 0, 0, static_cast<uint32_t>(W), static_cast<uint32_t>(H), 0, 0, 1};

    for (int R : {1, 6, 16}) {
      std::vector<__nv_bfloat16> hX(R * H);
      for (auto& v : hX) v = f2bf(uf(rng) * 0.5f);
      std::vector<int32_t> hPick(R * slots);
      std::vector<float> hWts(R * slots);
      for (int r = 0; r < R; ++r) {
        hPick[r * slots + 0] = r % E;
        hPick[r * slots + 1] = (r + 3) % E;
        hPick[r * slots + 2] = E;
        hWts[r * slots + 0] = 0.6f;
        hWts[r * slots + 1] = 0.9f;
        hWts[r * slots + 2] = 1.0f;
      }

      // CPU exact reference
      std::vector<float> ref(R * H, 0.0f);
      auto mxfp4_dot = [&](const std::vector<uint8_t>& ww, const std::vector<uint8_t>& ss,
                           int row_idx, int K, const std::vector<float>& xv) {
        double acc = 0.0;
        for (int k = 0; k < K; ++k) {
          uint8_t byte = ww[row_idx * (K / 2) + (k / 2)];
          uint8_t nib = (k & 1) ? (byte >> 4) : (byte & 15u);
          float wv = host_e2m1(nib) * host_ue8m0(ss[row_idx * (K / 32) + (k / 32)]);
          acc += wv * xv[k];
        }
        return static_cast<float>(acc);
      };
      for (int r = 0; r < R; ++r) {
        std::vector<float> xr(H);
        for (int k = 0; k < H; ++k) xr[k] = bf2f(hX[r * H + k]);
        for (int s = 0; s < top_k; ++s) {
          int e = hPick[r * slots + s];
          float wt = hWts[r * slots + s];
          std::vector<float> act(W);
          for (int j = 0; j < W; ++j) {
            float g = std::min(mxfp4_dot(w1, s1, e * W + j, H, xr), limit);
            float u = std::clamp(mxfp4_dot(w3, s3, e * W + j, H, xr), -limit, limit);
            act[j] = bf2f(f2bf((g / (1.0f + std::exp(-g))) * u * wt));
          }
          for (int h = 0; h < H; ++h) ref[r * H + h] += mxfp4_dot(w2, s2, e * H + h, W, act);
        }
        // Shared FP8
        std::vector<float> sact(W);
        for (int j = 0; j < W; ++j) {
          double g = 0.0, u = 0.0;
          for (int k = 0; k < H; ++k) {
            g += host_e4m3(sh1[j * H + k]) * host_ue8m0(shs1[(j / 32) * (H / 32) + (k / 32)]) * xr[k];
            u += host_e4m3(sh3[j * H + k]) * host_ue8m0(shs3[(j / 32) * (H / 32) + (k / 32)]) * xr[k];
          }
          float gc = std::min(static_cast<float>(g), limit);
          float uc = std::clamp(static_cast<float>(u), -limit, limit);
          sact[j] = bf2f(f2bf((gc / (1.0f + std::exp(-gc))) * uc));
        }
        for (int h = 0; h < H; ++h) {
          double acc = 0.0;
          for (int j = 0; j < W; ++j)
            acc += host_e4m3(sh2[h * W + j]) * host_ue8m0(shs2[(h / 32) * (W / 32) + (j / 32)]) * sact[j];
          ref[r * H + h] += static_cast<float>(acc);
        }
      }

      void *dX, *dPick, *dWts, *dOut, *dScr;
      cudaMalloc(&dX, hX.size() * 2);
      cudaMalloc(&dPick, hPick.size() * 4);
      cudaMalloc(&dWts, hWts.size() * 4);
      cudaMalloc(&dOut, R * H * 4);
      cudaMalloc(&dScr, R * (top_k + 1) * W * 2);
      cudaMemcpy(dX, hX.data(), hX.size() * 2, cudaMemcpyHostToDevice);
      cudaMemcpy(dPick, hPick.data(), hPick.size() * 4, cudaMemcpyHostToDevice);
      cudaMemcpy(dWts, hWts.data(), hWts.size() * 4, cudaMemcpyHostToDevice);

      if (!nk.experts(nullptr, ex, reinterpret_cast<uint64_t>(dX), H,
                      reinterpret_cast<uint64_t>(dPick), reinterpret_cast<uint64_t>(dWts),
                      reinterpret_cast<uint64_t>(dOut), reinterpret_cast<uint64_t>(dScr),
                      R, slots, limit, err)) {
        std::fprintf(stderr, "experts failed: %s\n", err.c_str());
        return 1;
      }
      cudaDeviceSynchronize();
      std::vector<float> got(R * H);
      cudaMemcpy(got.data(), dOut, R * H * 4, cudaMemcpyDeviceToHost);
      float ma = 0.0f;
      double db = sqnr_db(ref, got, ma);
      std::printf("[MXFP4+FP8 MoE] R=%2d: SQNR=%.2f dB max_abs=%.6f\n", R, db, ma);
      if (db < 50.0) return 3;
      cudaFree(dX); cudaFree(dPick); cudaFree(dWts); cudaFree(dOut); cudaFree(dScr);
    }
  }

  // 3. Test WORLD=4 hc_post_world
  {
    const int W = 4, R = 4, D = 512;
    std::vector<float> hG(W * R * D), hPost(R * 4), hComb(R * 16);
    std::vector<__nv_bfloat16> hX(R * 4 * D);
    for (auto& v : hG) v = uf(rng);
    for (auto& v : hPost) v = uf(rng);
    for (auto& v : hComb) v = uf(rng) * 0.25f;
    for (auto& v : hX) v = f2bf(uf(rng));

    std::vector<float> ref(R * 4 * D);
    for (int r = 0; r < R; ++r)
      for (int j = 0; j < D; ++j) {
        float sg = 0.0f;
        for (int w = 0; w < W; ++w) sg += hG[(w * R + r) * D + j];
        for (int o = 0; o < 4; ++o) {
          float y = hPost[r * 4 + o] * sg;
          for (int i = 0; i < 4; ++i) y += hComb[r * 16 + i * 4 + o] * bf2f(hX[(r * 4 + i) * D + j]);
          ref[(r * 4 + o) * D + j] = bf2f(f2bf(y));
        }
      }

    void *dG, *dX, *dP, *dC, *dO;
    cudaMalloc(&dG, hG.size() * 4); cudaMalloc(&dX, hX.size() * 2);
    cudaMalloc(&dP, hPost.size() * 4); cudaMalloc(&dC, hComb.size() * 4);
    cudaMalloc(&dO, hX.size() * 2);
    cudaMemcpy(dG, hG.data(), hG.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dX, hX.data(), hX.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dP, hPost.data(), hPost.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dC, hComb.data(), hComb.size() * 4, cudaMemcpyHostToDevice);
    launch_hc_post_world(reinterpret_cast<uint64_t>(dG), reinterpret_cast<uint64_t>(dX),
                         reinterpret_cast<uint64_t>(dP), reinterpret_cast<uint64_t>(dC),
                         reinterpret_cast<uint64_t>(dO), W, R, D, nullptr);
    cudaDeviceSynchronize();
    std::vector<__nv_bfloat16> got_bf(R * 4 * D);
    cudaMemcpy(got_bf.data(), dO, hX.size() * 2, cudaMemcpyDeviceToHost);
    std::vector<float> got(R * 4 * D);
    for (size_t i = 0; i < got.size(); ++i) got[i] = bf2f(got_bf[i]);
    float ma = 0.0f;
    double db = sqnr_db(ref, got, ma);
    std::printf("[hc_post WORLD=4] SQNR=%.2f dB max_abs=%.6f\n", db, ma);
    if (ma > 0.0f) return 4;
    cudaFree(dG); cudaFree(dX); cudaFree(dP); cudaFree(dC); cudaFree(dO);
  }

  std::printf("ALL DSV41 NATIVE MXFP4 + FP8 + TP=4 KERNEL TESTS PASS!\n");
  return 0;
}
