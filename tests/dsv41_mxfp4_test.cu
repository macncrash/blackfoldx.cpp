// Unit test for native DeepSeek-V4.1-Flash-1214 Blackwell CUDA kernels:
//   1. Exact one-hot / power-of-2 lane-swizzle checks (max_abs < 1e-4) for FP8, BF16, and MXFP4 MoE
//   2. FP8 (F8_E4M3 + F8_E8M0 32x32) multi-row GEMV (M=1, 6) & vectorized unpack + cuBLAS (M=32, 128)
//   3. BF16 multi-row GEMV (M=1, 6) & cuBLAS (M=32, 128)
//   4. Grouped MXFP4 routed MoE + FP8 32x32 shared expert:
//      - R=1, 6 (grouped decode), 16, 17 (TC boundary), 32, 64 (multi-tile TC + cuBLAS shared)
//      - Non-64-multiple width (W=160) & top_k=6 (scratch_bf16 FP32 reuse path)
//   5. CUDA Graph capture + multi-replay test for experts() at R=6 and R=16
//   6. Host dsv41_rope_extrapolate_check tests (avail_rows in {0,1,2,3}, YaRN mscale, nonlinear rejection)
//   7. Multi-rank WORLD=4 hc_post_world
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "blackfold/dsv41_engine.hpp"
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

// Deterministic one-hot / power-of-2 impulse check for MXFP4 routed MoE:
// Every (r, j) and (r, h) has a unique non-symmetric impulse so ANY MMA lane swap,
// K-permutation mismatch, or epilogue row/col transpose fails immediately with max_abs >= 0.25.
bool run_moe_onehot_exact_test(bf::dsv41::Dsv41NativeKernels& nk) {
  using namespace bf::dsv41;
  const int E = 4, H = 128, W = 96, top_k = 2, slots = 3;  // W=96 tests non-64-multiple TC boundary!
  const float limit = 10.0f;

  std::vector<uint8_t> w1(E * W * (H / 2), 0), s1(E * W * (H / 32), 127);  // scale = 1.0
  std::vector<uint8_t> w3(E * W * (H / 2), 0), s3(E * W * (H / 32), 127);
  std::vector<uint8_t> w2(E * H * (W / 2), 0), s2(E * H * (W / 32), 127);

  auto set_nib = [](std::vector<uint8_t>& buf, int row, int K, int k, uint8_t nib) {
    uint8_t& byte = buf[row * (K / 2) + (k / 2)];
    if (k & 1) {
      byte = static_cast<uint8_t>((byte & 0x0Fu) | ((nib & 0x0Fu) << 4));
    } else {
      byte = static_cast<uint8_t>((byte & 0xF0u) | (nib & 0x0Fu));
    }
  };

  // Encode distinct sparse exact nibbles: 1.0 (code 2), 2.0 (code 4), -1.0 (code 10), 0.5 (code 1).
  for (int e = 0; e < E; ++e) {
    for (int j = 0; j < W; ++j) {
      const int k1 = (j * 5 + e * 7) % H;
      const int k3 = (j * 11 + e * 13 + 3) % H;
      set_nib(w1, e * W + j, H, k1, (j & 1) ? 2u : 4u);   // +1.0 or +2.0
      set_nib(w3, e * W + j, H, k3, (j & 2) ? 10u : 2u);  // -1.0 or +1.0
    }
    for (int h = 0; h < H; ++h) {
      const int j2 = (h * 7 + e * 5 + 1) % W;
      set_nib(w2, e * H + h, W, j2, (h & 1) ? 1u : 2u);   // +0.5 or +1.0
    }
  }

  std::vector<void*> dev_allocs;
  auto up = [&](const std::vector<uint8_t>& v) -> uint64_t {
    void* p = nullptr;
    cudaMalloc(&p, v.size());
    cudaMemcpy(p, v.data(), v.size(), cudaMemcpyHostToDevice);
    dev_allocs.push_back(p);
    return reinterpret_cast<uint64_t>(p);
  };

  Dsv41Experts ex{};
  ex.is_native = true;
  ex.count = static_cast<uint32_t>(E + 1);
  ex.dims = static_cast<uint32_t>(H);
  ex.width = static_cast<uint32_t>(W);
  ex.mxfp4_w1 = up(w1); ex.mxfp4_s1 = up(s1);
  ex.mxfp4_w3 = up(w3); ex.mxfp4_s3 = up(s3);
  ex.mxfp4_w2 = up(w2); ex.mxfp4_s2 = up(s2);

  auto mxfp4_dot = [&](const std::vector<uint8_t>& ww, const std::vector<uint8_t>& ss,
                       int row_idx, int K, const std::vector<float>& xv) {
    double acc = 0.0;
    for (int k = 0; k < K; ++k) {
      uint8_t byte = ww[row_idx * (K / 2) + (k / 2)];
      uint8_t nib = (k & 1) ? (byte >> 4) : (byte & 15u);
      float wv = host_e2m1(nib) * host_ue8m0(ss[row_idx * (K / 32) + (k / 32)]);
      acc += static_cast<double>(wv) * static_cast<double>(xv[k]);
    }
    return static_cast<float>(acc);
  };

  bool ok = true;
  std::string err;
  for (int R : {1, 6, 16, 17, 32}) {
    std::vector<__nv_bfloat16> hX(R * H, f2bf(0.0f));
    for (int r = 0; r < R; ++r) {
      // Unique non-symmetric per-row pattern of exact powers of 2
      for (int k = 0; k < H; ++k) {
        if (((k + r * 3) & 7) == 0) {
          float sign = ((k + r) & 1) ? -1.0f : 1.0f;
          float mag = (((k ^ r) & 3) == 0) ? 1.0f : 0.5f;
          hX[r * H + k] = f2bf(sign * mag);
        }
      }
    }
    std::vector<int32_t> hPick(R * slots);
    std::vector<float> hWts(R * slots);
    for (int r = 0; r < R; ++r) {
      hPick[r * slots + 0] = (r % 2 == 0) ? 0 : 1;
      hPick[r * slots + 1] = (r + 2) % E;
      hPick[r * slots + 2] = E;
      hWts[r * slots + 0] = 0.5f;
      hWts[r * slots + 1] = 1.0f;
      hWts[r * slots + 2] = 1.0f;
    }

    std::vector<float> ref(R * H, 0.0f);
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
    }

    void *dX, *dPick, *dWts, *dOut, *dScr;
    cudaMalloc(&dX, hX.size() * 2);
    cudaMalloc(&dPick, hPick.size() * 4);
    cudaMalloc(&dWts, hWts.size() * 4);
    cudaMalloc(&dOut, R * H * 4);
    cudaMalloc(&dScr, R * slots * W * 2);
    cudaMemcpy(dX, hX.data(), hX.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dPick, hPick.data(), hPick.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dWts, hWts.data(), hWts.size() * 4, cudaMemcpyHostToDevice);

    if (!nk.experts(nullptr, ex, reinterpret_cast<uint64_t>(dX), H,
                    reinterpret_cast<uint64_t>(dPick), reinterpret_cast<uint64_t>(dWts),
                    reinterpret_cast<uint64_t>(dOut), reinterpret_cast<uint64_t>(dScr),
                    R, slots, limit, err, 0)) {
      std::fprintf(stderr, "onehot experts R=%d failed: %s\n", R, err.c_str());
      ok = false;
    } else {
      cudaDeviceSynchronize();
      std::vector<float> got(R * H);
      cudaMemcpy(got.data(), dOut, R * H * 4, cudaMemcpyDeviceToHost);
      float ma = 0.0f;
      double db = sqnr_db(ref, got, ma);
      std::printf("[MXFP4 One-Hot Exact] R=%2d: SQNR=%.2f dB max_abs=%.6f\n", R, db, ma);
      if (ma >= 1e-4f) {
        std::fprintf(stderr, "FAIL: MXFP4 one-hot max_abs=%.6f >= 1e-4 (lane/index mismatch!)\n", ma);
        ok = false;
      }
    }
    cudaFree(dX); cudaFree(dPick); cudaFree(dWts); cudaFree(dOut); cudaFree(dScr);
    if (!ok) break;
  }

  for (void* p : dev_allocs) cudaFree(p);
  return ok;
}

bool run_moe_case(bf::dsv41::Dsv41NativeKernels& nk, std::mt19937& rng, int E, int H, int W,
                  int top_k, const std::vector<int>& r_list, bool force_duplicates,
                  const char* label) {
  using namespace bf::dsv41;
  std::uniform_real_distribution<float> uf(-1.0f, 1.0f);
  std::uniform_int_distribution<int> u_e4(0, 255);
  const int slots = top_k + 1;
  const float limit = 10.0f;

  std::vector<uint8_t> w1(E * W * (H / 2)), s1(E * W * (H / 32));
  std::vector<uint8_t> w3(E * W * (H / 2)), s3(E * W * (H / 32));
  std::vector<uint8_t> w2(E * H * (W / 2)), s2(E * H * (W / 32));
  for (auto* v : {&w1, &w3, &w2})
    for (auto& b : *v) b = static_cast<uint8_t>(u_e4(rng));
  for (auto* v : {&s1, &s3, &s2})
    for (auto& b : *v) b = static_cast<uint8_t>(122 + (rng() % 5));  // 2^-5..2^-1

  std::vector<uint8_t> sh1(W * H), shs1(((W + 31) / 32) * (H / 32));
  std::vector<uint8_t> sh3(W * H), shs3(((W + 31) / 32) * (H / 32));
  std::vector<uint8_t> sh2(H * W), shs2(((H + 31) / 32) * (W / 32));
  for (auto* v : {&sh1, &sh3, &sh2})
    for (auto& b : *v) {
      uint8_t x = static_cast<uint8_t>(u_e4(rng));
      if ((x & 0x7Fu) == 0x7Fu) x = 0;
      b = x;
    }
  for (auto* v : {&shs1, &shs3, &shs2})
    for (auto& b : *v) b = static_cast<uint8_t>(120 + (rng() % 4));

  std::vector<void*> dev_allocs;
  auto up = [&](const std::vector<uint8_t>& v) -> uint64_t {
    void* p = nullptr;
    cudaMalloc(&p, v.size());
    cudaMemcpy(p, v.data(), v.size(), cudaMemcpyHostToDevice);
    dev_allocs.push_back(p);
    return reinterpret_cast<uint64_t>(p);
  };

  Dsv41Experts ex{};
  ex.is_native = true;
  ex.count = static_cast<uint32_t>(E + 1);
  ex.dims = static_cast<uint32_t>(H);
  ex.width = static_cast<uint32_t>(W);
  ex.mxfp4_w1 = up(w1); ex.mxfp4_s1 = up(s1);
  ex.mxfp4_w3 = up(w3); ex.mxfp4_s3 = up(s3);
  ex.mxfp4_w2 = up(w2); ex.mxfp4_s2 = up(s2);
  ex.sh_w1 = {up(sh1), up(shs1), 0, 0, static_cast<uint32_t>(H), static_cast<uint32_t>(W), 0, 0, 1};
  ex.sh_w3 = {up(sh3), up(shs3), 0, 0, static_cast<uint32_t>(H), static_cast<uint32_t>(W), 0, 0, 1};
  ex.sh_w2 = {up(sh2), up(shs2), 0, 0, static_cast<uint32_t>(W), static_cast<uint32_t>(H), 0, 0, 1};

  void* dWS = nullptr;
  cudaMalloc(&dWS, static_cast<size_t>(W) * static_cast<size_t>(H) * 2);
  dev_allocs.push_back(dWS);

  auto mxfp4_dot = [&](const std::vector<uint8_t>& ww, const std::vector<uint8_t>& ss,
                       int row_idx, int K, const std::vector<float>& xv) {
    double acc = 0.0;
    for (int k = 0; k < K; ++k) {
      uint8_t byte = ww[row_idx * (K / 2) + (k / 2)];
      uint8_t nib = (k & 1) ? (byte >> 4) : (byte & 15u);
      float wv = host_e2m1(nib) * host_ue8m0(ss[row_idx * (K / 32) + (k / 32)]);
      acc += static_cast<double>(wv) * static_cast<double>(xv[k]);
    }
    return static_cast<float>(acc);
  };

  auto compute_ref = [&](int R, const std::vector<__nv_bfloat16>& hX,
                         const std::vector<int32_t>& hPick,
                         const std::vector<float>& hWts) {
    std::vector<float> ref(R * H, 0.0f);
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
      std::vector<float> sact(W);
      for (int j = 0; j < W; ++j) {
        double g = 0.0, u = 0.0;
        for (int k = 0; k < H; ++k) {
          g += static_cast<double>(host_e4m3(sh1[j * H + k]) *
                                   host_ue8m0(shs1[(j / 32) * (H / 32) + (k / 32)])) *
               xr[k];
          u += static_cast<double>(host_e4m3(sh3[j * H + k]) *
                                   host_ue8m0(shs3[(j / 32) * (H / 32) + (k / 32)])) *
               xr[k];
        }
        float gc = std::min(static_cast<float>(g), limit);
        float uc = std::clamp(static_cast<float>(u), -limit, limit);
        sact[j] = bf2f(f2bf((gc / (1.0f + std::exp(-gc))) * uc));
      }
      for (int h = 0; h < H; ++h) {
        double acc = 0.0;
        for (int j = 0; j < W; ++j)
          acc += static_cast<double>(host_e4m3(sh2[h * W + j]) *
                                     host_ue8m0(shs2[(h / 32) * (W / 32) + (j / 32)])) *
                 sact[j];
        ref[r * H + h] += static_cast<float>(acc);
      }
    }
    return ref;
  };

  bool ok = true;
  std::string err;
  for (int R : r_list) {
    std::vector<__nv_bfloat16> hX(R * H);
    for (auto& v : hX) v = f2bf(uf(rng) * 0.5f);
    std::vector<int32_t> hPick(R * slots);
    std::vector<float> hWts(R * slots);
    for (int r = 0; r < R; ++r) {
      for (int s = 0; s < top_k; ++s) {
        if (force_duplicates && s == 0) {
          hPick[r * slots + s] = (r % 3 == 0) ? 1 : 0;
        } else {
          hPick[r * slots + s] = (r + s * 3) % E;
        }
        hWts[r * slots + s] = 0.4f + 0.15f * static_cast<float>(s);
      }
      hPick[r * slots + top_k] = E;
      hWts[r * slots + top_k] = 1.0f;
    }

    std::vector<float> ref = compute_ref(R, hX, hPick, hWts);

    void *dX, *dPick, *dWts, *dOut, *dScr;
    cudaMalloc(&dX, hX.size() * 2);
    cudaMalloc(&dPick, hPick.size() * 4);
    cudaMalloc(&dWts, hWts.size() * 4);
    cudaMalloc(&dOut, R * H * 4);
    cudaMalloc(&dScr, R * slots * W * 2);
    cudaMemcpy(dX, hX.data(), hX.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dPick, hPick.data(), hPick.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dWts, hWts.data(), hWts.size() * 4, cudaMemcpyHostToDevice);

    if (!nk.experts(nullptr, ex, reinterpret_cast<uint64_t>(dX), H,
                    reinterpret_cast<uint64_t>(dPick), reinterpret_cast<uint64_t>(dWts),
                    reinterpret_cast<uint64_t>(dOut), reinterpret_cast<uint64_t>(dScr),
                    R, slots, limit, err, reinterpret_cast<uint64_t>(dWS))) {
      std::fprintf(stderr, "experts [%s] R=%d failed: %s\n", label, R, err.c_str());
      ok = false;
    } else {
      cudaDeviceSynchronize();
      std::vector<float> got(R * H);
      cudaMemcpy(got.data(), dOut, R * H * 4, cudaMemcpyDeviceToHost);
      float ma = 0.0f;
      double db = sqnr_db(ref, got, ma);
      std::printf("[MXFP4+FP8 MoE %s] R=%2d (E=%d H=%d W=%d k=%d): SQNR=%.2f dB max_abs=%.6f\n",
                  label, R, E, H, W, top_k, db, ma);
      if (db < 50.0) {
        std::fprintf(stderr, "FAIL: SQNR %.2f < 50.0 dB\n", db);
        ok = false;
      }
    }

    // CUDA Graph capture + multi-replay test at R=6 (grouped decode) and R=16 (TC boundary)
    if (ok && (R == 6 || R == 16) && std::strcmp(label, "dup+tc") == 0) {
      cudaStream_t gstream = nullptr;
      cudaGraph_t graph = nullptr;
      cudaGraphExec_t exec = nullptr;
      if (cudaStreamCreateWithFlags(&gstream, cudaStreamNonBlocking) != cudaSuccess ||
          cudaStreamBeginCapture(gstream, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        std::fprintf(stderr, "FAIL: cudaStreamBeginCapture failed at R=%d\n", R);
        ok = false;
      } else {
        bool cap_ok = nk.experts(reinterpret_cast<Stream>(gstream), ex,
                                 reinterpret_cast<uint64_t>(dX), H,
                                 reinterpret_cast<uint64_t>(dPick),
                                 reinterpret_cast<uint64_t>(dWts),
                                 reinterpret_cast<uint64_t>(dOut),
                                 reinterpret_cast<uint64_t>(dScr),
                                 R, slots, limit, err, reinterpret_cast<uint64_t>(dWS));
        cudaError_t end_ce = cudaStreamEndCapture(gstream, &graph);
        if (!cap_ok || end_ce != cudaSuccess || !graph ||
            cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) != cudaSuccess) {
          std::fprintf(stderr, "FAIL: CUDA graph capture/instantiate failed at R=%d: %s\n",
                       R, err.c_str());
          ok = false;
        } else {
          // Replay 1 (original hX) and Replay 2 (fresh hX2)
          for (int rep = 0; rep < 2 && ok; ++rep) {
            std::vector<__nv_bfloat16> hX_rep = hX;
            if (rep == 1) {
              for (auto& v : hX_rep) v = f2bf(uf(rng) * 0.5f);
            }
            std::vector<float> ref_rep = compute_ref(R, hX_rep, hPick, hWts);
            cudaMemcpyAsync(dX, hX_rep.data(), hX_rep.size() * 2, cudaMemcpyHostToDevice, gstream);
            if (cudaGraphLaunch(exec, gstream) != cudaSuccess ||
                cudaStreamSynchronize(gstream) != cudaSuccess) {
              std::fprintf(stderr, "FAIL: CUDA graph replay %d failed at R=%d\n", rep, R);
              ok = false;
            } else {
              std::vector<float> got_rep(R * H);
              cudaMemcpy(got_rep.data(), dOut, R * H * 4, cudaMemcpyDeviceToHost);
              float ma = 0.0f;
              double db = sqnr_db(ref_rep, got_rep, ma);
              std::printf("[CUDA Graph Replay %d] R=%2d: SQNR=%.2f dB max_abs=%.6f\n",
                          rep + 1, R, db, ma);
              if (db < 50.0) {
                std::fprintf(stderr, "FAIL: Graph replay SQNR %.2f < 50.0 dB\n", db);
                ok = false;
              }
            }
          }
        }
      }
      if (exec) cudaGraphExecDestroy(exec);
      if (graph) cudaGraphDestroy(graph);
      if (gstream) cudaStreamDestroy(gstream);
    }

    cudaFree(dX);
    cudaFree(dPick);
    cudaFree(dWts);
    cudaFree(dOut);
    cudaFree(dScr);
    if (!ok) break;
  }

  for (void* p : dev_allocs) cudaFree(p);
  return ok;
}

bool run_rope_extrapolate_tests() {
  using bf::dsv41::dsv41_rope_extrapolate_check;
  const size_t half = 32;

  // 1. Edge cases: avail_rows in {0, 1, 2} MUST return false
  for (size_t avail : {size_t(0), size_t(1), size_t(2)}) {
    std::vector<float> c(avail * half, 1.0f), s(avail * half, 0.0f);
    if (dsv41_rope_extrapolate_check(c, s, avail, 16, half, nullptr)) {
      std::fprintf(stderr, "FAIL: RoPE avail_rows=%zu should have been rejected\n", avail);
      return false;
    }
  }

  // 2. Minimum valid prefix avail_rows = 3 -> extrapolate to 128
  {
    const double mscale = 1.12;
    std::vector<double> inv_freq(half);
    for (size_t j = 0; j < half; ++j)
      inv_freq[j] = std::pow(10000.0, -2.0 * static_cast<double>(j) / 64.0);
    std::vector<float> c(3 * half), s(3 * half);
    for (size_t p = 0; p < 3; ++p)
      for (size_t j = 0; j < half; ++j) {
        c[p * half + j] = static_cast<float>(mscale * std::cos(static_cast<double>(p) * inv_freq[j]));
        s[p * half + j] = static_cast<float>(mscale * std::sin(static_cast<double>(p) * inv_freq[j]));
      }
    double verr = 0.0;
    if (!dsv41_rope_extrapolate_check(c, s, 3, 128, half, &verr)) {
      std::fprintf(stderr, "FAIL: RoPE avail_rows=3 rejected\n");
      return false;
    }
    double max_err = 0.0;
    for (size_t p = 3; p < 128; ++p)
      for (size_t j = 0; j < half; ++j) {
        max_err = std::max(max_err, std::fabs(c[p * half + j] - mscale * std::cos(p * inv_freq[j])));
        max_err = std::max(max_err, std::fabs(s[p * half + j] - mscale * std::sin(p * inv_freq[j])));
      }
    std::printf("[RoPE avail=3->128] verify_err=%.2e max_extrap_err=%.2e\n", verr, max_err);
    if (max_err > 1e-4) return false;
  }

  // 3. YaRN mscale=1.18 long extrapolation (4096 -> 16384), bit-exact prefix check
  {
    const size_t avail = 4096, target = 16384;
    const double mscale = 1.18;
    std::vector<double> inv_freq(half);
    for (size_t j = 0; j < half; ++j) {
      inv_freq[j] = std::pow(10000.0, -2.0 * static_cast<double>(j) / 64.0);
      if (j > 10) inv_freq[j] /= 4.0;
    }
    std::vector<float> c(avail * half), s(avail * half);
    for (size_t p = 0; p < avail; ++p)
      for (size_t j = 0; j < half; ++j) {
        c[p * half + j] = static_cast<float>(mscale * std::cos(static_cast<double>(p) * inv_freq[j]));
        s[p * half + j] = static_cast<float>(mscale * std::sin(static_cast<double>(p) * inv_freq[j]));
      }
    std::vector<float> c0 = c, s0 = s;
    double verr = 0.0;
    if (!dsv41_rope_extrapolate_check(c, s, avail, target, half, &verr)) {
      std::fprintf(stderr, "FAIL: RoPE YaRN 4096->16384 rejected\n");
      return false;
    }
    if (std::memcmp(c.data(), c0.data(), avail * half * sizeof(float)) != 0 ||
        std::memcmp(s.data(), s0.data(), avail * half * sizeof(float)) != 0) {
      std::fprintf(stderr, "FAIL: RoPE prefix modified!\n");
      return false;
    }
    double max_err = 0.0;
    for (size_t p = avail; p < target; ++p)
      for (size_t j = 0; j < half; ++j) {
        max_err = std::max(max_err, std::fabs(c[p * half + j] - mscale * std::cos(p * inv_freq[j])));
        max_err = std::max(max_err, std::fabs(s[p * half + j] - mscale * std::sin(p * inv_freq[j])));
      }
    std::printf("[RoPE YaRN 4096->16384] verify_err=%.2e max_extrap_err=%.2e\n", verr, max_err);
    if (max_err > 1e-5) return false;
  }

  // 4. Nonlinear / mid-table corrupted rejection
  {
    const size_t avail = 200;
    std::vector<float> c(avail * half), s(avail * half);
    for (size_t p = 0; p < avail; ++p)
      for (size_t j = 0; j < half; ++j) {
        double ang = 0.01 * p + 0.0005 * p * p;
        c[p * half + j] = static_cast<float>(std::cos(ang));
        s[p * half + j] = static_cast<float>(std::sin(ang));
      }
    if (dsv41_rope_extrapolate_check(c, s, avail, 400, half, nullptr) || c.size() != avail * half) {
      std::fprintf(stderr, "FAIL: RoPE nonlinear table was not rejected cleanly\n");
      return false;
    }
    std::printf("[RoPE Nonlinear Rejection] PASS\n");
  }
  return true;
}

struct EnvGuard {
  std::string name;
  bool had_prev = false;
  std::string prev;
  explicit EnvGuard(const char* k) : name(k) {
    if (const char* v = std::getenv(k)) {
      had_prev = true;
      prev = v;
    }
  }
  void set(const char* v) const {
    if (v) {
      setenv(name.c_str(), v, 1);
    } else {
      unsetenv(name.c_str());
    }
  }
  ~EnvGuard() {
    if (had_prev) {
      setenv(name.c_str(), prev.c_str(), 1);
    } else {
      unsetenv(name.c_str());
    }
  }
};

// Dedicated unit test + timing comparison for W4A8 L2-banded direct-W2 vs W4A8 pair+reduce:
//   - R=256 (single band BAND_M=2048 & 2-band BAND_M=128) + R=256 timing A/B
//   - R=300 (non-aligned row count, 3-band BAND_M=128)
//   - R=2500 (multi-band BAND_M=1024 -> 1024+1024+452, plus single-band BAND_M=0)
// Exercises non-128-multiple H=192, shared FP8 expert mxfp8_x_q8 reuse, invalid pick=-1,
// and poisoned dOut to verify per-band zeroing.
bool run_w4a8_direct_band_tests(bf::dsv41::Dsv41NativeKernels& nk, std::mt19937& rng) {
  using namespace bf::dsv41;
  const char* w4a8_env = std::getenv("BLACKFOLD_DSV41_W4A8");
  if (w4a8_env && w4a8_env[0] == '0') {
    std::printf("[W4A8 Direct+Band] skipped (BLACKFOLD_DSV41_W4A8=0)\n");
    return true;
  }

  EnvGuard g_pf_w4a4("BLACKFOLD_DSV41_PREFILL_W4A4");
  g_pf_w4a4.set("0");
  EnvGuard g_direct("BLACKFOLD_DSV41_W4A8_DIRECT");
  EnvGuard g_band("BLACKFOLD_DSV41_W4A8_BAND_M");

  const int E = 8, H = 192, W = 128, top_k = 6, slots = top_k + 1;
  const float limit = 10.0f;
  std::uniform_real_distribution<float> uf(-1.0f, 1.0f);
  std::uniform_int_distribution<int> u8(0, 255), us(124, 128), us_fp8(118, 122);

  std::vector<uint8_t> hW1(E * W * (H / 2)), hS1(E * W * (H / 32));
  std::vector<uint8_t> hW3(E * W * (H / 2)), hS3(E * W * (H / 32));
  std::vector<uint8_t> hW2(E * H * (W / 2)), hS2(E * H * (W / 32));
  std::vector<uint8_t> hSh1(W * H), hShS1((W / 32) * (H / 32));
  std::vector<uint8_t> hSh3(W * H), hShS3((W / 32) * (H / 32));
  std::vector<uint8_t> hSh2(H * W), hShS2((H / 32) * (W / 32));
  for (auto* v : {&hW1, &hW3, &hW2})
    for (auto& b : *v) b = static_cast<uint8_t>(u8(rng));
  for (auto* v : {&hS1, &hS3, &hS2})
    for (auto& b : *v) b = static_cast<uint8_t>(us(rng));
  for (auto* v : {&hShS1, &hShS3, &hShS2})
    for (auto& b : *v) b = static_cast<uint8_t>(us_fp8(rng));
  for (auto* v : {&hSh1, &hSh3, &hSh2})
    for (auto& b : *v) {
      uint8_t x = static_cast<uint8_t>(u8(rng));
      if ((x & 0x7Fu) == 0x7Fu) x = 0x38;
      b = x;
    }

  std::vector<void*> dev_w;
  auto up8 = [&](const std::vector<uint8_t>& v) -> uint64_t {
    void* p = nullptr;
    cudaMalloc(&p, v.size());
    cudaMemcpy(p, v.data(), v.size(), cudaMemcpyHostToDevice);
    dev_w.push_back(p);
    return reinterpret_cast<uint64_t>(p);
  };
  Dsv41Experts ex{};
  ex.is_native = true;
  ex.count = static_cast<uint32_t>(E + 1);
  ex.dims = static_cast<uint32_t>(H);
  ex.width = static_cast<uint32_t>(W);
  ex.mxfp4_w1 = up8(hW1); ex.mxfp4_s1 = up8(hS1);
  ex.mxfp4_w3 = up8(hW3); ex.mxfp4_s3 = up8(hS3);
  ex.mxfp4_w2 = up8(hW2); ex.mxfp4_s2 = up8(hS2);
  ex.sh_w1 = {up8(hSh1), up8(hShS1), 0, 0, uint32_t(H), uint32_t(W), 0, 0, 1};
  ex.sh_w3 = {up8(hSh3), up8(hShS3), 0, 0, uint32_t(H), uint32_t(W), 0, 0, 1};
  ex.sh_w2 = {up8(hSh2), up8(hShS2), 0, 0, uint32_t(W), uint32_t(H), 0, 0, 1};

  void* dWS = nullptr;
  cudaMalloc(&dWS, static_cast<size_t>(W) * static_cast<size_t>(H) * 2);
  dev_w.push_back(dWS);

  auto eval_cpu_row = [&](int r, const std::vector<__nv_bfloat16>& hX,
                          const std::vector<int32_t>& hPick, const std::vector<float>& hWts,
                          float* out_row) {
    std::vector<float> xr(H);
    for (int k = 0; k < H; ++k) xr[k] = bf2f(hX[static_cast<size_t>(r) * H + k]);
    std::fill(out_row, out_row + H, 0.0f);
    for (int s = 0; s < top_k; ++s) {
      int e = hPick[static_cast<size_t>(r) * slots + s];
      if (e < 0 || e >= E) continue;
      float wt = hWts[static_cast<size_t>(r) * slots + s];
      std::vector<float> act(W, 0.0f);
      for (int j = 0; j < W; ++j) {
        double g = 0.0, u = 0.0;
        for (int k = 0; k < H; ++k) {
          uint8_t b1 = hW1[(e * W + j) * (H / 2) + (k >> 1)];
          uint8_t b3 = hW3[(e * W + j) * (H / 2) + (k >> 1)];
          float w1 = host_e2m1((k & 1) ? (b1 >> 4) : (b1 & 15)) *
                     host_ue8m0(hS1[(e * W + j) * (H / 32) + (k >> 5)]);
          float w3 = host_e2m1((k & 1) ? (b3 >> 4) : (b3 & 15)) *
                     host_ue8m0(hS3[(e * W + j) * (H / 32) + (k >> 5)]);
          g += xr[k] * w1;
          u += xr[k] * w3;
        }
        float gc = std::min(static_cast<float>(g), limit);
        float uc = std::clamp(static_cast<float>(u), -limit, limit);
        act[j] = (gc / (1.0f + std::exp(-gc))) * uc * wt;
      }
      for (int h = 0; h < H; ++h) {
        double acc = 0.0;
        for (int j = 0; j < W; ++j) {
          uint8_t b2 = hW2[(e * H + h) * (W / 2) + (j >> 1)];
          float w2 = host_e2m1((j & 1) ? (b2 >> 4) : (b2 & 15)) *
                     host_ue8m0(hS2[(e * H + h) * (W / 32) + (j >> 5)]);
          acc += act[j] * w2;
        }
        out_row[h] += static_cast<float>(acc);
      }
    }
    std::vector<float> sact(W);
    for (int j = 0; j < W; ++j) {
      double g = 0.0, u = 0.0;
      for (int k = 0; k < H; ++k) {
        g += static_cast<double>(host_e4m3(hSh1[j * H + k]) *
                                 host_ue8m0(hShS1[(j / 32) * (H / 32) + (k / 32)])) * xr[k];
        u += static_cast<double>(host_e4m3(hSh3[j * H + k]) *
                                 host_ue8m0(hShS3[(j / 32) * (H / 32) + (k / 32)])) * xr[k];
      }
      float gc = std::min(static_cast<float>(g), limit);
      float uc = std::clamp(static_cast<float>(u), -limit, limit);
      sact[j] = (gc / (1.0f + std::exp(-gc))) * uc;
    }
    for (int h = 0; h < H; ++h) {
      double acc = 0.0;
      for (int j = 0; j < W; ++j)
        acc += static_cast<double>(host_e4m3(hSh2[h * W + j]) *
                                   host_ue8m0(hShS2[(h / 32) * (W / 32) + (j / 32)])) * sact[j];
      out_row[h] += static_cast<float>(acc);
    }
  };

  struct DirectCase {
    int R;
    std::vector<int> band_ms;
    bool run_timing;
  };
  const std::vector<DirectCase> cases = {
      {256, {2048, 128}, true},
      {300, {128, 256}, false},
      {2500, {1024, 0}, false},
  };

  bool ok = true;
  std::string err;
  for (const auto& tc : cases) {
    const int R = tc.R;
    std::vector<__nv_bfloat16> hX(static_cast<size_t>(R) * H);
    for (auto& v : hX) v = f2bf(uf(rng) * 0.5f);
    std::vector<int32_t> hPick(static_cast<size_t>(R) * slots);
    std::vector<float> hWts(static_cast<size_t>(R) * slots);
    for (int r = 0; r < R; ++r) {
      for (int s = 0; s < top_k; ++s) {
        hPick[static_cast<size_t>(r) * slots + s] =
            ((r % 97 == 5) && s == 2) ? -1 : ((r * 3 + s * 5) % E);
        hWts[static_cast<size_t>(r) * slots + s] = 0.25f + 0.05f * static_cast<float>(s);
      }
      hPick[static_cast<size_t>(r) * slots + top_k] = E;
      hWts[static_cast<size_t>(r) * slots + top_k] = 1.0f;
    }

    void *dX = nullptr, *dPick = nullptr, *dWts = nullptr, *dOut = nullptr, *dScr = nullptr;
    cudaMalloc(&dX, hX.size() * 2);
    cudaMalloc(&dPick, hPick.size() * 4);
    cudaMalloc(&dWts, hWts.size() * 4);
    cudaMalloc(&dOut, static_cast<size_t>(R) * H * 4);
    cudaMalloc(&dScr, static_cast<size_t>(R) * slots * W * 2);
    cudaMemcpy(dX, hX.data(), hX.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dPick, hPick.data(), hPick.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dWts, hWts.data(), hWts.size() * 4, cudaMemcpyHostToDevice);

    // Exact FP32 reference: full CPU for R <= 512, GPU exact TC + 64-row CPU spot-check for R=2500
    std::vector<float> ref_full(static_cast<size_t>(R) * H, 0.0f);
    std::vector<int> cpu_rows;
    std::vector<float> ref_cpu_sub;
    if (R <= 512) {
      for (int r = 0; r < R; ++r) {
        eval_cpu_row(r, hX, hPick, hWts, ref_full.data() + static_cast<size_t>(r) * H);
      }
    } else {
      Dsv41NativeKernels::set_force_exact_moe(true);
      cudaMemset(dOut, 0x42, static_cast<size_t>(R) * H * 4);
      if (!nk.experts(nullptr, ex, reinterpret_cast<uint64_t>(dX), H,
                      reinterpret_cast<uint64_t>(dPick), reinterpret_cast<uint64_t>(dWts),
                      reinterpret_cast<uint64_t>(dOut), reinterpret_cast<uint64_t>(dScr),
                      static_cast<size_t>(R), slots, limit, err,
                      reinterpret_cast<uint64_t>(dWS))) {
        Dsv41NativeKernels::set_force_exact_moe(false);
        std::fprintf(stderr, "W4A8 direct test exact ref R=%d failed: %s\n", R, err.c_str());
        ok = false;
      } else {
        Dsv41NativeKernels::set_force_exact_moe(false);
        cudaDeviceSynchronize();
        cudaMemcpy(ref_full.data(), dOut, ref_full.size() * 4, cudaMemcpyDeviceToHost);
      }
      for (int i = 0; i < 64; ++i) {
        const int r = (i * (R - 1)) / 63;
        cpu_rows.push_back(r);
      }
      ref_cpu_sub.resize(cpu_rows.size() * H);
      for (size_t i = 0; i < cpu_rows.size(); ++i) {
        eval_cpu_row(cpu_rows[i], hX, hPick, hWts, ref_cpu_sub.data() + i * H);
      }
    }

    // Baseline: W4A8 pair+reduce (DIRECT=0)
    std::vector<float> got_pair(static_cast<size_t>(R) * H, 0.0f);
    if (ok) {
      g_direct.set("0");
      g_band.set(nullptr);
      cudaMemset(dOut, 0x42, static_cast<size_t>(R) * H * 4);
      if (!nk.experts(nullptr, ex, reinterpret_cast<uint64_t>(dX), H,
                      reinterpret_cast<uint64_t>(dPick), reinterpret_cast<uint64_t>(dWts),
                      reinterpret_cast<uint64_t>(dOut), reinterpret_cast<uint64_t>(dScr),
                      static_cast<size_t>(R), slots, limit, err,
                      reinterpret_cast<uint64_t>(dWS))) {
        std::fprintf(stderr, "W4A8 pair+reduce R=%d failed: %s\n", R, err.c_str());
        ok = false;
      } else {
        cudaDeviceSynchronize();
        cudaMemcpy(got_pair.data(), dOut, got_pair.size() * 4, cudaMemcpyDeviceToHost);
      }
    }

    // Direct + banding variants
    for (int bm : tc.band_ms) {
      if (!ok) break;
      g_direct.set("1");
      std::string bm_str = std::to_string(bm);
      g_band.set(bm_str.c_str());
      cudaMemset(dOut, 0x42, static_cast<size_t>(R) * H * 4);
      if (!nk.experts(nullptr, ex, reinterpret_cast<uint64_t>(dX), H,
                      reinterpret_cast<uint64_t>(dPick), reinterpret_cast<uint64_t>(dWts),
                      reinterpret_cast<uint64_t>(dOut), reinterpret_cast<uint64_t>(dScr),
                      static_cast<size_t>(R), slots, limit, err,
                      reinterpret_cast<uint64_t>(dWS))) {
        std::fprintf(stderr, "W4A8 direct R=%d BAND_M=%d failed: %s\n", R, bm, err.c_str());
        ok = false;
        break;
      }
      cudaDeviceSynchronize();
      std::vector<float> got_direct(static_cast<size_t>(R) * H);
      cudaMemcpy(got_direct.data(), dOut, got_direct.size() * 4, cudaMemcpyDeviceToHost);

      float ma_ref = 0.0f, ma_pair = 0.0f;
      double db_ref = sqnr_db(ref_full, got_direct, ma_ref);
      double db_pair = sqnr_db(got_pair, got_direct, ma_pair);
      double db_cpu = db_ref;
      if (!cpu_rows.empty()) {
        std::vector<float> got_sub(cpu_rows.size() * H);
        for (size_t i = 0; i < cpu_rows.size(); ++i) {
          std::memcpy(got_sub.data() + i * H,
                      got_direct.data() + static_cast<size_t>(cpu_rows[i]) * H, H * sizeof(float));
        }
        float ma_cpu = 0.0f;
        db_cpu = sqnr_db(ref_cpu_sub, got_sub, ma_cpu);
      }
      std::printf(
          "[W4A8 Direct R=%4d BAND_M=%4d] vs_exact=%.2f dB (cpu=%.2f dB) | vs_pair=%.2f dB "
          "(max_abs=%.6f)\n",
          R, bm, db_ref, db_cpu, db_pair, ma_pair);
      if (db_ref < 26.0 || db_cpu < 26.0) {
        std::fprintf(stderr, "FAIL: W4A8 direct R=%d BAND_M=%d vs_exact=%.2f (cpu=%.2f) < 26.0 dB\n",
                     R, bm, db_ref, db_cpu);
        ok = false;
      }
      if (db_pair < 42.0) {
        std::fprintf(stderr, "FAIL: W4A8 direct R=%d BAND_M=%d vs_pair=%.2f < 42.0 dB\n",
                     R, bm, db_pair);
        ok = false;
      }
    }

    // Timing comparison at R=256 (pair+reduce vs direct)
    if (ok && tc.run_timing) {
      auto time_mode = [&](const char* direct_v, const char* band_v) -> float {
        g_direct.set(direct_v);
        g_band.set(band_v);
        for (int w = 0; w < 3; ++w) {
          nk.experts(nullptr, ex, reinterpret_cast<uint64_t>(dX), H,
                     reinterpret_cast<uint64_t>(dPick), reinterpret_cast<uint64_t>(dWts),
                     reinterpret_cast<uint64_t>(dOut), reinterpret_cast<uint64_t>(dScr),
                     static_cast<size_t>(R), slots, limit, err,
                     reinterpret_cast<uint64_t>(dWS));
        }
        cudaDeviceSynchronize();
        cudaEvent_t ev0, ev1;
        cudaEventCreate(&ev0);
        cudaEventCreate(&ev1);
        cudaEventRecord(ev0);
        constexpr int kIters = 10;
        for (int it = 0; it < kIters; ++it) {
          nk.experts(nullptr, ex, reinterpret_cast<uint64_t>(dX), H,
                     reinterpret_cast<uint64_t>(dPick), reinterpret_cast<uint64_t>(dWts),
                     reinterpret_cast<uint64_t>(dOut), reinterpret_cast<uint64_t>(dScr),
                     static_cast<size_t>(R), slots, limit, err,
                     reinterpret_cast<uint64_t>(dWS));
        }
        cudaEventRecord(ev1);
        cudaEventSynchronize(ev1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        cudaEventDestroy(ev0);
        cudaEventDestroy(ev1);
        return ms / static_cast<float>(kIters);
      };
      const float ms_pair = time_mode("0", nullptr);
      const float ms_direct = time_mode("1", "2048");
      std::printf("[W4A8 Timing R=%d] pair+reduce=%.3f ms | direct=%.3f ms (%.2fx)\n",
                  R, ms_pair, ms_direct, ms_pair / std::max(ms_direct, 1e-6f));
    }

    cudaFree(dX);
    cudaFree(dPick);
    cudaFree(dWts);
    cudaFree(dOut);
    cudaFree(dScr);
    if (!ok) break;
  }

  for (void* p : dev_w) cudaFree(p);
  return ok;
}

}  // namespace

int run_moe_bench(bf::dsv41::Dsv41NativeKernels& nk, int only_r, int iters) {
  using namespace bf::dsv41;
  const int E = 384, H = 5120, W = 576, top_k = 6, slots = top_k + 1;
  const char* w4a8_env = std::getenv("BLACKFOLD_DSV41_W4A8");
  const bool w4a8_on = !w4a8_env || w4a8_env[0] != '0';
  const bool env_pinned =
      (std::getenv("BLACKFOLD_DSV41_W4A8_DIRECT") != nullptr) ||
      (std::getenv("BLACKFOLD_DSV41_W4A8_BAND_M") != nullptr);
  const bool sweep_direct = w4a8_on && !env_pinned;

  std::printf("=== DSV41 Routed MoE Bench (%s) E=%d H=%d W=%d K=%d iters=%d ===\n",
              w4a8_on ? (sweep_direct ? "W4A8 sweep" : "W4A8") : "W4A4", E, H, W, top_k, iters);

  const size_t w13_bytes = static_cast<size_t>(E) * W * (H / 2);
  const size_t s13_bytes = static_cast<size_t>(E) * W * (H / 32);
  const size_t w2_bytes = static_cast<size_t>(E) * H * (W / 2);
  const size_t s2_bytes = static_cast<size_t>(E) * H * (W / 32);

  void *dW1 = nullptr, *dS1 = nullptr, *dW3 = nullptr, *dS3 = nullptr, *dW2 = nullptr,
       *dS2 = nullptr;
  if (cudaMalloc(&dW1, w13_bytes) != cudaSuccess || cudaMalloc(&dS1, s13_bytes) != cudaSuccess ||
      cudaMalloc(&dW3, w13_bytes) != cudaSuccess || cudaMalloc(&dS3, s13_bytes) != cudaSuccess ||
      cudaMalloc(&dW2, w2_bytes) != cudaSuccess || cudaMalloc(&dS2, s2_bytes) != cudaSuccess) {
    std::fprintf(stderr, "bench weight cudaMalloc failed\n");
    return 10;
  }
  cudaMemset(dW1, 0x22, w13_bytes);
  cudaMemset(dS1, 126, s13_bytes);
  cudaMemset(dW3, 0x22, w13_bytes);
  cudaMemset(dS3, 126, s13_bytes);
  cudaMemset(dW2, 0x22, w2_bytes);
  cudaMemset(dS2, 126, s2_bytes);

  Dsv41Experts ex{};
  ex.is_native = true;
  ex.count = static_cast<uint32_t>(E + 1);
  ex.dims = static_cast<uint32_t>(H);
  ex.width = static_cast<uint32_t>(W);
  ex.mxfp4_w1 = reinterpret_cast<uint64_t>(dW1);
  ex.mxfp4_s1 = reinterpret_cast<uint64_t>(dS1);
  ex.mxfp4_w3 = reinterpret_cast<uint64_t>(dW3);
  ex.mxfp4_s3 = reinterpret_cast<uint64_t>(dS3);
  ex.mxfp4_w2 = reinterpret_cast<uint64_t>(dW2);
  ex.mxfp4_s2 = reinterpret_cast<uint64_t>(dS2);

  std::vector<int> rs;
  if (only_r > 0) {
    rs.push_back(only_r);
  } else {
    rs = {8192, 16384};
  }
  const int max_r = *std::max_element(rs.begin(), rs.end());
  std::string err;
  if (!nk.reserve(static_cast<size_t>(max_r), top_k, E, W, H, err)) {
    std::fprintf(stderr, "bench reserve failed: %s\n", err.c_str());
    return 10;
  }

  EnvGuard g_pf_w4a4("BLACKFOLD_DSV41_PREFILL_W4A4");
  g_pf_w4a4.set("0");
  EnvGuard g_direct("BLACKFOLD_DSV41_W4A8_DIRECT");
  EnvGuard g_band("BLACKFOLD_DSV41_W4A8_BAND_M");

  struct BenchCfg {
    const char* label;
    const char* direct_val;
    const char* band_val;
  };
  std::vector<BenchCfg> cfgs;
  if (sweep_direct) {
    cfgs = {
        {"pair+reduce", "0", nullptr},
        {"direct BAND=1024", "1", "1024"},
        {"direct BAND=2048", "1", "2048"},
        {"direct BAND=4096", "1", "4096"},
        {"direct BAND=16384", "1", "16384"},
    };
  } else {
    cfgs = {{w4a8_on ? "W4A8" : "W4A4", nullptr, nullptr}};
  }

  std::mt19937 rng(1234);
  std::uniform_int_distribution<int> ue(0, E - 1);
  for (int R : rs) {
    std::vector<int32_t> hPick(static_cast<size_t>(R) * slots);
    std::vector<float> hWts(static_cast<size_t>(R) * slots, 1.0f / top_k);
    for (int r = 0; r < R; ++r) {
      for (int s = 0; s < top_k; ++s) {
        hPick[static_cast<size_t>(r) * slots + s] = (r * 7 + s * 61 + ue(rng)) % E;
      }
      hPick[static_cast<size_t>(r) * slots + top_k] = E;
      hWts[static_cast<size_t>(r) * slots + top_k] = 1.0f;
    }
    void *dX = nullptr, *dPick = nullptr, *dWts = nullptr, *dOut = nullptr, *dScr = nullptr;
    cudaMalloc(&dX, static_cast<size_t>(R) * H * 2);
    cudaMalloc(&dPick, hPick.size() * 4);
    cudaMalloc(&dWts, hWts.size() * 4);
    cudaMalloc(&dOut, static_cast<size_t>(R) * H * 4);
    cudaMalloc(&dScr, static_cast<size_t>(R) * slots * W * 2);
    cudaMemset(dX, 0x3F, static_cast<size_t>(R) * H * 2);
    cudaMemcpy(dPick, hPick.data(), hPick.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dWts, hWts.data(), hWts.size() * 4, cudaMemcpyHostToDevice);

    float baseline_ms = 0.0f;
    for (size_t ci = 0; ci < cfgs.size(); ++ci) {
      if (sweep_direct) {
        g_direct.set(cfgs[ci].direct_val);
        g_band.set(cfgs[ci].band_val);
      }
      // Warmup
      for (int w = 0; w < 2; ++w) {
        if (!nk.experts(nullptr, ex, reinterpret_cast<uint64_t>(dX), H,
                        reinterpret_cast<uint64_t>(dPick), reinterpret_cast<uint64_t>(dWts),
                        reinterpret_cast<uint64_t>(dOut), reinterpret_cast<uint64_t>(dScr),
                        static_cast<size_t>(R), slots, 0.0f, err, 0)) {
          std::fprintf(stderr, "bench warmup R=%d [%s] failed: %s\n", R, cfgs[ci].label,
                       err.c_str());
          return 10;
        }
      }
      cudaDeviceSynchronize();

      cudaEvent_t ev0, ev1;
      cudaEventCreate(&ev0);
      cudaEventCreate(&ev1);
      cudaEventRecord(ev0);
      for (int it = 0; it < iters; ++it) {
        if (!nk.experts(nullptr, ex, reinterpret_cast<uint64_t>(dX), H,
                        reinterpret_cast<uint64_t>(dPick), reinterpret_cast<uint64_t>(dWts),
                        reinterpret_cast<uint64_t>(dOut), reinterpret_cast<uint64_t>(dScr),
                        static_cast<size_t>(R), slots, 0.0f, err, 0)) {
          std::fprintf(stderr, "bench R=%d [%s] failed: %s\n", R, cfgs[ci].label, err.c_str());
          return 10;
        }
      }
      cudaEventRecord(ev1);
      cudaEventSynchronize(ev1);
      float total_ms = 0.0f;
      cudaEventElapsedTime(&total_ms, ev0, ev1);
      const float ms = total_ms / static_cast<float>(iters);
      if (ci == 0) baseline_ms = ms;
      if (sweep_direct && ci > 0) {
        std::printf("[BENCH %-18s] R=%5d: %6.3f ms/layer (%.2fx vs pair+reduce)\n",
                    cfgs[ci].label, R, ms, baseline_ms / std::max(ms, 1e-6f));
      } else {
        std::printf("[BENCH %-18s] R=%5d: %6.3f ms/layer\n", cfgs[ci].label, R, ms);
      }
      cudaEventDestroy(ev0);
      cudaEventDestroy(ev1);
    }

    cudaFree(dX);
    cudaFree(dPick);
    cudaFree(dWts);
    cudaFree(dOut);
    cudaFree(dScr);
  }
  cudaFree(dW1);
  cudaFree(dS1);
  cudaFree(dW3);
  cudaFree(dS3);
  cudaFree(dW2);
  cudaFree(dS2);
  return 0;
}

double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
    nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
  }
  const double den = std::sqrt(na * nb);
  return (den > 1e-24) ? (dot / den) : 1.0;
}

bool all_finite(const std::vector<float>& v) {
  for (float x : v) {
    if (!std::isfinite(x)) return false;
  }
  return true;
}

// Helper: quantize host float [N, K] (normal-distributed weights) into FP8 E4M3 + 32x32 UE8M0.
void host_pack_fp8_32x32(const std::vector<float>& src, int N, int K,
                         std::vector<uint8_t>& out_w, std::vector<uint8_t>& out_s) {
  const int nb_n = (N + 31) / 32;
  const int nb_k = K / 32;
  out_w.assign(static_cast<size_t>(N) * K, 0);
  out_s.assign(static_cast<size_t>(nb_n) * nb_k, 127);
  for (int bn = 0; bn < nb_n; ++bn) {
    for (int bk = 0; bk < nb_k; ++bk) {
      float am = 0.0f;
      for (int rn = 0; rn < 32 && bn * 32 + rn < N; ++rn) {
        for (int rk = 0; rk < 32; ++rk) {
          am = std::max(am, std::fabs(src[static_cast<size_t>(bn * 32 + rn) * K + bk * 32 + rk]));
        }
      }
      uint8_t sc_u8 = 127u;
      float inv_sc = 0.0f;
      if (am > 0.0f) {
        int exp = 0;
        std::frexp(am / 448.0f, &exp);
        int biased = std::clamp(exp + 127, 1, 254);
        sc_u8 = static_cast<uint8_t>(biased);
        inv_sc = 1.0f / host_ue8m0(sc_u8);
      }
      out_s[static_cast<size_t>(bn) * nb_k + bk] = sc_u8;
      for (int rn = 0; rn < 32 && bn * 32 + rn < N; ++rn) {
        for (int rk = 0; rk < 32; ++rk) {
          const float v = src[static_cast<size_t>(bn * 32 + rn) * K + bk * 32 + rk] * inv_sc;
          out_w[static_cast<size_t>(bn * 32 + rn) * K + bk * 32 + rk] =
              static_cast<uint8_t>(__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3));
        }
      }
    }
  }
}

bool run_decode_dense_fp4_linear_test(bf::dsv41::Dsv41NativeKernels& nk, std::mt19937& rng) {
  using namespace bf::dsv41;
  std::normal_distribution<float> nd(0.0f, 0.05f);
  std::uniform_real_distribution<float> uf(-1.0f, 1.0f);
  std::string err;

  for (int K : {2048, 5120}) {
    const int N = 256;
    std::vector<float> hWf(static_cast<size_t>(N) * K);
    for (float& v : hWf) v = nd(rng);
    // Inject one zero block to verify zero-scale handling.
    for (int k = 0; k < 32; ++k) hWf[k] = 0.0f;

    std::vector<uint8_t> hW, hS;
    host_pack_fp8_32x32(hWf, N, K, hW, hS);

    void *dW = nullptr, *dS = nullptr, *dQ4 = nullptr, *dF16S = nullptr, *dWS = nullptr;
    cudaMalloc(&dW, hW.size());
    cudaMalloc(&dS, hS.size());
    cudaMalloc(&dQ4, static_cast<size_t>(N) * (K / 2));
    cudaMalloc(&dF16S, static_cast<size_t>(N) * (K / 32) * sizeof(__half));
    cudaMalloc(&dWS, static_cast<size_t>(N) * K * 2);
    cudaMemcpy(dW, hW.data(), hW.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dS, hS.data(), hS.size(), cudaMemcpyHostToDevice);

    if (!Dsv41NativeKernels::quantize_fp8_32x32_to_mxfp4_f16s(
            nullptr, reinterpret_cast<uint64_t>(dW), reinterpret_cast<uint64_t>(dS),
            reinterpret_cast<uint64_t>(dQ4), reinterpret_cast<uint64_t>(dF16S), N, K, err)) {
      std::fprintf(stderr, "FAIL: quantize_fp8_32x32_to_mxfp4_f16s K=%d: %s\n", K, err.c_str());
      return false;
    }

    Dsv41Linear lin_fp8{};
    lin_fp8.words = reinterpret_cast<uint64_t>(dW);
    lin_fp8.scales = reinterpret_cast<uint64_t>(dS);
    lin_fp8.k = static_cast<uint32_t>(K);
    lin_fp8.n = static_cast<uint32_t>(N);
    lin_fp8.fmt = 1;

    Dsv41Linear lin_fp4 = lin_fp8;
    lin_fp4.fp4_words = reinterpret_cast<uint64_t>(dQ4);
    lin_fp4.fp4_scales = reinterpret_cast<uint64_t>(dF16S);

    for (int M : {1, 6, 16, 24, 48}) {
      std::vector<__nv_bfloat16> hX(static_cast<size_t>(M) * K);
      for (auto& x : hX) x = f2bf(uf(rng));
      void *dX = nullptr, *dYref = nullptr, *dYgot = nullptr, *dYex = nullptr;
      cudaMalloc(&dX, hX.size() * 2);
      cudaMalloc(&dYref, static_cast<size_t>(M) * N * 4);
      cudaMalloc(&dYgot, static_cast<size_t>(M) * N * 4);
      cudaMalloc(&dYex, static_cast<size_t>(M) * N * 4);
      cudaMemcpy(dX, hX.data(), hX.size() * 2, cudaMemcpyHostToDevice);

      for (bool out_f32 : {false, true}) {
        const Exl3DType dt = out_f32 ? Exl3DType::F32 : Exl3DType::BF16;
        if (!nk.linear(nullptr, lin_fp8, reinterpret_cast<uint64_t>(dX), K,
                       reinterpret_cast<uint64_t>(dYref), N, dt, M,
                       reinterpret_cast<uint64_t>(dWS), nullptr, err)) {
          std::fprintf(stderr, "FAIL: fp8 ref linear M=%d K=%d: %s\n", M, K, err.c_str());
          return false;
        }
        if (!nk.linear(nullptr, lin_fp4, reinterpret_cast<uint64_t>(dX), K,
                       reinterpret_cast<uint64_t>(dYgot), N, dt, M,
                       reinterpret_cast<uint64_t>(dWS), nullptr, err)) {
          std::fprintf(stderr, "FAIL: fp4 dec linear M=%d K=%d: %s\n", M, K, err.c_str());
          return false;
        }
        Dsv41NativeKernels::set_force_exact_moe(true);
        const bool ex_ok = nk.linear(nullptr, lin_fp4, reinterpret_cast<uint64_t>(dX), K,
                                     reinterpret_cast<uint64_t>(dYex), N, dt, M,
                                     reinterpret_cast<uint64_t>(dWS), nullptr, err);
        Dsv41NativeKernels::set_force_exact_moe(false);
        if (!ex_ok) {
          std::fprintf(stderr, "FAIL: fp4 exact fallback linear M=%d K=%d: %s\n", M, K,
                       err.c_str());
          return false;
        }
        cudaDeviceSynchronize();

        std::vector<float> yref(static_cast<size_t>(M) * N);
        std::vector<float> ygot(static_cast<size_t>(M) * N);
        std::vector<float> yex(static_cast<size_t>(M) * N);
        if (out_f32) {
          cudaMemcpy(yref.data(), dYref, yref.size() * 4, cudaMemcpyDeviceToHost);
          cudaMemcpy(ygot.data(), dYgot, ygot.size() * 4, cudaMemcpyDeviceToHost);
          cudaMemcpy(yex.data(), dYex, yex.size() * 4, cudaMemcpyDeviceToHost);
        } else {
          std::vector<__nv_bfloat16> b0(yref.size()), b1(ygot.size()), b2(yex.size());
          cudaMemcpy(b0.data(), dYref, b0.size() * 2, cudaMemcpyDeviceToHost);
          cudaMemcpy(b1.data(), dYgot, b1.size() * 2, cudaMemcpyDeviceToHost);
          cudaMemcpy(b2.data(), dYex, b2.size() * 2, cudaMemcpyDeviceToHost);
          for (size_t i = 0; i < yref.size(); ++i) {
            yref[i] = bf2f(b0[i]);
            ygot[i] = bf2f(b1[i]);
            yex[i] = bf2f(b2[i]);
          }
        }

        if (!all_finite(ygot) || !all_finite(yex)) {
          std::fprintf(stderr, "FAIL: non-finite output in decode-dense FP4 linear M=%d K=%d\n",
                       M, K);
          return false;
        }
        const double cos = cosine_sim(yref, ygot);
        float ex_ma = 0.0f;
        const double ex_db = sqnr_db(yref, yex, ex_ma);
        std::printf("[Decode-FP4 Linear] K=%4d M=%2d %s: cos=%.5f exact_fallback_SQNR=%.1f dB\n",
                    K, M, out_f32 ? "F32 " : "BF16", cos, ex_db);
        if (cos < 0.99 || ex_db < 50.0) {
          std::fprintf(stderr, "FAIL: cos=%.5f (<0.99) or exact_fallback SQNR=%.1f (<50)\n", cos,
                       ex_db);
          return false;
        }
      }
      cudaFree(dX); cudaFree(dYref); cudaFree(dYgot); cudaFree(dYex);
    }
    cudaFree(dW); cudaFree(dS); cudaFree(dQ4); cudaFree(dF16S); cudaFree(dWS);
  }
  return true;
}

bool run_decode_dense_fp4_shared_expert_test(bf::dsv41::Dsv41NativeKernels& nk, std::mt19937& rng) {
  using namespace bf::dsv41;
  std::normal_distribution<float> nd(0.0f, 0.05f);
  std::uniform_real_distribution<float> uf(-1.0f, 1.0f);
  std::string err;

  struct Shape {
    int H;
    int W;
    const char* tag;
  };
  const Shape shapes[2] = {
      {512, 256, "w2_s8"},
      {512, 1152, "w2_warp"},
  };

  for (const auto& sh : shapes) {
    const int E = 2, H = sh.H, W = sh.W, top_k = 2, slots = 3;
    const float limit = 10.0f;
    // Zero routed weights so shared-expert accuracy is tested cleanly in isolation.
    std::vector<uint8_t> rw1(E * W * (H / 2), 0), rs1(E * W * (H / 32), 127);
    std::vector<uint8_t> rw3(E * W * (H / 2), 0), rs3(E * W * (H / 32), 127);
    std::vector<uint8_t> rw2(E * H * (W / 2), 0), rs2(E * H * (W / 32), 127);

    std::vector<float> f1(static_cast<size_t>(W) * H), f3(static_cast<size_t>(W) * H),
        f2(static_cast<size_t>(H) * W);
    for (float& v : f1) v = nd(rng);
    for (float& v : f3) v = nd(rng);
    for (float& v : f2) v = nd(rng);

    std::vector<uint8_t> sh1, shs1, sh3, shs3, sh2, shs2;
    host_pack_fp8_32x32(f1, W, H, sh1, shs1);
    host_pack_fp8_32x32(f3, W, H, sh3, shs3);
    host_pack_fp8_32x32(f2, H, W, sh2, shs2);

    std::vector<void*> dev_a;
    auto up8 = [&](const std::vector<uint8_t>& v) -> uint64_t {
      void* p = nullptr;
      cudaMalloc(&p, v.size());
      cudaMemcpy(p, v.data(), v.size(), cudaMemcpyHostToDevice);
      dev_a.push_back(p);
      return reinterpret_cast<uint64_t>(p);
    };
    auto alloc = [&](size_t bytes) -> uint64_t {
      void* p = nullptr;
      cudaMalloc(&p, bytes);
      dev_a.push_back(p);
      return reinterpret_cast<uint64_t>(p);
    };

    Dsv41Experts ex_fp8{};
    ex_fp8.is_native = true;
    ex_fp8.count = static_cast<uint32_t>(E + 1);
    ex_fp8.dims = static_cast<uint32_t>(H);
    ex_fp8.width = static_cast<uint32_t>(W);
    ex_fp8.mxfp4_w1 = up8(rw1); ex_fp8.mxfp4_s1 = up8(rs1);
    ex_fp8.mxfp4_w3 = up8(rw3); ex_fp8.mxfp4_s3 = up8(rs3);
    ex_fp8.mxfp4_w2 = up8(rw2); ex_fp8.mxfp4_s2 = up8(rs2);
    ex_fp8.sh_w1 = {up8(sh1), up8(shs1), 0, 0, uint32_t(H), uint32_t(W), 0, 0, 1};
    ex_fp8.sh_w3 = {up8(sh3), up8(shs3), 0, 0, uint32_t(H), uint32_t(W), 0, 0, 1};
    ex_fp8.sh_w2 = {up8(sh2), up8(shs2), 0, 0, uint32_t(W), uint32_t(H), 0, 0, 1};

    Dsv41Experts ex_fp4 = ex_fp8;
    auto quant_sh = [&](Dsv41Linear& lin) -> bool {
      lin.fp4_words = alloc(static_cast<size_t>(lin.n) * (lin.k / 2));
      lin.fp4_scales = alloc(static_cast<size_t>(lin.n) * (lin.k / 32) * sizeof(__half));
      return Dsv41NativeKernels::quantize_fp8_32x32_to_mxfp4_f16s(
          nullptr, lin.words, lin.scales, lin.fp4_words, lin.fp4_scales, lin.n, lin.k, err);
    };
    if (!quant_sh(ex_fp4.sh_w1) || !quant_sh(ex_fp4.sh_w3) || !quant_sh(ex_fp4.sh_w2)) {
      std::fprintf(stderr, "FAIL: quant_sh failed: %s\n", err.c_str());
      for (void* p : dev_a) cudaFree(p);
      return false;
    }
    const uint64_t dWS = alloc(static_cast<size_t>(W) * H * 2);

    for (int R : {1, 6, 16, 24, 48}) {
      std::vector<__nv_bfloat16> hX(static_cast<size_t>(R) * H);
      for (auto& x : hX) x = f2bf(uf(rng));
      std::vector<int32_t> hPick(static_cast<size_t>(R) * slots, -1);
      std::vector<float> hWts(static_cast<size_t>(R) * slots, 0.0f);
      for (int r = 0; r < R; ++r) {
        hPick[static_cast<size_t>(r) * slots + top_k] = E;
        hWts[static_cast<size_t>(r) * slots + top_k] = 1.0f;
      }

      void *dX = nullptr, *dPick = nullptr, *dWts = nullptr, *dOutRef = nullptr,
           *dOutGot = nullptr, *dOutEx = nullptr, *dScr = nullptr;
      cudaMalloc(&dX, hX.size() * 2);
      cudaMalloc(&dPick, hPick.size() * 4);
      cudaMalloc(&dWts, hWts.size() * 4);
      cudaMalloc(&dOutRef, static_cast<size_t>(R) * H * 4);
      cudaMalloc(&dOutGot, static_cast<size_t>(R) * H * 4);
      cudaMalloc(&dOutEx, static_cast<size_t>(R) * H * 4);
      cudaMalloc(&dScr, static_cast<size_t>(R) * slots * W * 2);
      cudaMemcpy(dX, hX.data(), hX.size() * 2, cudaMemcpyHostToDevice);
      cudaMemcpy(dPick, hPick.data(), hPick.size() * 4, cudaMemcpyHostToDevice);
      cudaMemcpy(dWts, hWts.data(), hWts.size() * 4, cudaMemcpyHostToDevice);

      bool ok = nk.experts(nullptr, ex_fp8, reinterpret_cast<uint64_t>(dX), H,
                           reinterpret_cast<uint64_t>(dPick), reinterpret_cast<uint64_t>(dWts),
                           reinterpret_cast<uint64_t>(dOutRef), reinterpret_cast<uint64_t>(dScr),
                           R, slots, limit, err, dWS) &&
                nk.experts(nullptr, ex_fp4, reinterpret_cast<uint64_t>(dX), H,
                           reinterpret_cast<uint64_t>(dPick), reinterpret_cast<uint64_t>(dWts),
                           reinterpret_cast<uint64_t>(dOutGot), reinterpret_cast<uint64_t>(dScr),
                           R, slots, limit, err, dWS);
      if (ok) {
        Dsv41NativeKernels::set_force_exact_moe(true);
        ok = nk.experts(nullptr, ex_fp4, reinterpret_cast<uint64_t>(dX), H,
                        reinterpret_cast<uint64_t>(dPick), reinterpret_cast<uint64_t>(dWts),
                        reinterpret_cast<uint64_t>(dOutEx), reinterpret_cast<uint64_t>(dScr),
                        R, slots, limit, err, dWS);
        Dsv41NativeKernels::set_force_exact_moe(false);
      }
      if (!ok) {
        std::fprintf(stderr, "FAIL: shared FP4 experts (%s) R=%d: %s\n", sh.tag, R, err.c_str());
        return false;
      }
      cudaDeviceSynchronize();
      std::vector<float> yref(static_cast<size_t>(R) * H), ygot(static_cast<size_t>(R) * H),
          yex(static_cast<size_t>(R) * H);
      cudaMemcpy(yref.data(), dOutRef, yref.size() * 4, cudaMemcpyDeviceToHost);
      cudaMemcpy(ygot.data(), dOutGot, ygot.size() * 4, cudaMemcpyDeviceToHost);
      cudaMemcpy(yex.data(), dOutEx, yex.size() * 4, cudaMemcpyDeviceToHost);

      if (!all_finite(ygot) || !all_finite(yex)) {
        std::fprintf(stderr, "FAIL: non-finite output in shared FP4 (%s) R=%d\n", sh.tag, R);
        return false;
      }
      const double cos = cosine_sim(yref, ygot);
      float ex_ma = 0.0f;
      const double ex_db = sqnr_db(yref, yex, ex_ma);
      std::printf("[Decode-FP4 Shared %s] R=%2d (H=%d W=%d): cos=%.5f exact_fallback_SQNR=%.1f dB\n",
                  sh.tag, R, H, W, cos, ex_db);
      cudaFree(dX); cudaFree(dPick); cudaFree(dWts);
      cudaFree(dOutRef); cudaFree(dOutGot); cudaFree(dOutEx); cudaFree(dScr);
      // Three cascaded 4-bit Gaussian matmuls (W1, W3, W2 through SwiGLU) have theoretical
      // optimal cosine ~sqrt(1 - 3 * 0.0084) ~= 0.9873 (measured ~0.9872); require >= 0.98
      // while keeping single-matmul linear >= 0.99 and exact fallback strictly lossless.
      if (cos < 0.98 || ex_db < 50.0) {
        std::fprintf(stderr, "FAIL: shared FP4 cos=%.5f (<0.98) or exact SQNR=%.1f (<50)\n", cos,
                     ex_db);
        for (void* p : dev_a) cudaFree(p);
        return false;
      }
    }
    for (void* p : dev_a) cudaFree(p);
  }
  return true;
}

bool run_oea_prune_pick_tests(bf::dsv41::Dsv41NativeKernels& nk, std::mt19937& rng) {
  using namespace bf::dsv41;
  std::uniform_real_distribution<float> uf(-1.0f, 1.0f);
  std::uniform_int_distribution<int> u8(0, 255);
  std::string err;

  const int E = 16, H = 128, W = 96, top_k = 8, slots = 9;
  const float limit = 10.0f;
  std::vector<uint8_t> hW1(E * W * (H / 2)), hS1(E * W * (H / 32), 124);
  std::vector<uint8_t> hW3(E * W * (H / 2)), hS3(E * W * (H / 32), 124);
  std::vector<uint8_t> hW2(E * H * (W / 2)), hS2(E * H * (W / 32), 124);
  for (auto* v : {&hW1, &hW3, &hW2})
    for (auto& b : *v) b = static_cast<uint8_t>(u8(rng));

  std::vector<void*> dev_w;
  auto up8 = [&](const std::vector<uint8_t>& v) -> uint64_t {
    void* p = nullptr;
    cudaMalloc(&p, v.size());
    cudaMemcpy(p, v.data(), v.size(), cudaMemcpyHostToDevice);
    dev_w.push_back(p);
    return reinterpret_cast<uint64_t>(p);
  };
  Dsv41Experts ex{};
  ex.is_native = true;
  ex.count = static_cast<uint32_t>(E + 1);
  ex.dims = static_cast<uint32_t>(H);
  ex.width = static_cast<uint32_t>(W);
  ex.mxfp4_w1 = up8(hW1); ex.mxfp4_s1 = up8(hS1);
  ex.mxfp4_w3 = up8(hW3); ex.mxfp4_s3 = up8(hS3);
  ex.mxfp4_w2 = up8(hW2); ex.mxfp4_s2 = up8(hS2);

  for (int R : {1, 6, 48}) {
    for (bool renorm : {true, false}) {
      std::vector<int32_t> hPick(static_cast<size_t>(R) * slots);
      std::vector<float> hWts(static_cast<size_t>(R) * slots);
      std::vector<int> exp_kept(R, 0);
      std::vector<float> orig_wtot(R, 0.0f);

      for (int r = 0; r < R; ++r) {
        const int pat = r % 3;
        float wrow[8];
        int32_t prow[8];
        for (int s = 0; s < top_k; ++s) prow[s] = (r + s * 2) % E;
        if (pat == 0) {
          // Dominant expert -> tests min_k=3 floor (single expert > 0.65, must still keep 3).
          const float tmp[8] = {0.80f, 0.06f, 0.05f, 0.03f, 0.02f, 0.02f, 0.01f, 0.01f};
          std::memcpy(wrow, tmp, sizeof(tmp));
          exp_kept[r] = 3;
        } else if (pat == 1) {
          // Uniform weights -> tests cumulative threshold (6 * 0.125 = 0.75 >= 0.65).
          for (int s = 0; s < top_k; ++s) wrow[s] = 0.125f;
          exp_kept[r] = 6;
        } else {
          // Unsorted order: heaviest at slots 5 (0.35), 2 (0.25), 7 (0.15), 0 (0.10)...
          // Top-3 sum = 0.75 >= 0.65 -> keeps exactly slots {5, 2, 7}.
          const float tmp[8] = {0.10f, 0.04f, 0.25f, 0.03f, 0.03f, 0.35f, 0.05f, 0.15f};
          std::memcpy(wrow, tmp, sizeof(tmp));
          exp_kept[r] = 3;
        }
        float wt = 0.0f;
        for (int s = 0; s < top_k; ++s) {
          hPick[static_cast<size_t>(r) * slots + s] = prow[s];
          hWts[static_cast<size_t>(r) * slots + s] = wrow[s];
          wt += wrow[s];
        }
        orig_wtot[r] = wt;
        hPick[static_cast<size_t>(r) * slots + top_k] = E;  // shared expert slot
        hWts[static_cast<size_t>(r) * slots + top_k] = 1.25f;
      }

      const std::vector<int32_t> origPick = hPick;
      const std::vector<float> origWts = hWts;

      void *dPick = nullptr, *dWts = nullptr;
      cudaMalloc(&dPick, hPick.size() * 4);
      cudaMalloc(&dWts, hWts.size() * 4);
      cudaMemcpy(dPick, hPick.data(), hPick.size() * 4, cudaMemcpyHostToDevice);
      cudaMemcpy(dWts, hWts.data(), hWts.size() * 4, cudaMemcpyHostToDevice);

      if (launch_oea_prune_pick(reinterpret_cast<uint64_t>(dPick),
                                reinterpret_cast<uint64_t>(dWts), static_cast<size_t>(R),
                                static_cast<size_t>(slots), static_cast<size_t>(top_k),
                                /*min_k=*/3, /*cum_thresh=*/0.65f, renorm, nullptr) != 0) {
        std::fprintf(stderr, "FAIL: launch_oea_prune_pick R=%d renorm=%d\n", R, renorm ? 1 : 0);
        return false;
      }
      cudaDeviceSynchronize();
      std::vector<int32_t> gotPick(hPick.size());
      std::vector<float> gotWts(hWts.size());
      cudaMemcpy(gotPick.data(), dPick, gotPick.size() * 4, cudaMemcpyDeviceToHost);
      cudaMemcpy(gotWts.data(), dWts, gotWts.size() * 4, cudaMemcpyDeviceToHost);

      for (int r = 0; r < R; ++r) {
        // Shared slot MUST remain untouched
        if (gotPick[static_cast<size_t>(r) * slots + top_k] != E ||
            gotWts[static_cast<size_t>(r) * slots + top_k] != 1.25f) {
          std::fprintf(stderr, "FAIL: OEA modified shared slot at R=%d r=%d\n", R, r);
          return false;
        }
        int kept = 0;
        float sum_w = 0.0f;
        for (int s = 0; s < top_k; ++s) {
          const int32_t p = gotPick[static_cast<size_t>(r) * slots + s];
          const float w = gotWts[static_cast<size_t>(r) * slots + s];
          if (p >= 0) {
            ++kept;
            sum_w += w;
            if (!renorm && std::fabs(w - origWts[static_cast<size_t>(r) * slots + s]) > 1e-6f) {
              std::fprintf(stderr, "FAIL: OEA renorm=false altered kept weight\n");
              return false;
            }
          } else {
            if (p != -1 || w != 0.0f) {
              std::fprintf(stderr, "FAIL: OEA pruned slot not (-1, 0.0f)\n");
              return false;
            }
          }
        }
        if (kept != exp_kept[r]) {
          std::fprintf(stderr, "FAIL: OEA R=%d r=%d kept=%d != expected=%d\n", R, r, kept,
                       exp_kept[r]);
          return false;
        }
        if (renorm && std::fabs(sum_w - orig_wtot[r]) > 1e-5f) {
          std::fprintf(stderr, "FAIL: OEA renorm sum=%.6f != orig=%.6f\n", sum_w, orig_wtot[r]);
          return false;
        }
        if (r % 3 == 2) {
          // Verify unsorted top-3 slots {5, 2, 7} kept and others pruned
          for (int s : {5, 2, 7}) {
            if (gotPick[static_cast<size_t>(r) * slots + s] !=
                origPick[static_cast<size_t>(r) * slots + s]) {
              std::fprintf(stderr, "FAIL: OEA unsorted top slot %d was wrongly pruned\n", s);
              return false;
            }
          }
        }
      }

      // End-to-end experts() compatibility with pruned pick=-1 (when renorm==true)
      if (renorm) {
        std::vector<__nv_bfloat16> hX(static_cast<size_t>(R) * H);
        for (auto& x : hX) x = f2bf(uf(rng) * 0.5f);
        void *dX = nullptr, *dOut = nullptr, *dScr = nullptr;
        cudaMalloc(&dX, hX.size() * 2);
        cudaMalloc(&dOut, static_cast<size_t>(R) * H * 4);
        cudaMalloc(&dScr, static_cast<size_t>(R) * slots * W * 2);
        cudaMemcpy(dX, hX.data(), hX.size() * 2, cudaMemcpyHostToDevice);

        if (!nk.experts(nullptr, ex, reinterpret_cast<uint64_t>(dX), H,
                        reinterpret_cast<uint64_t>(dPick), reinterpret_cast<uint64_t>(dWts),
                        reinterpret_cast<uint64_t>(dOut), reinterpret_cast<uint64_t>(dScr),
                        static_cast<size_t>(R), static_cast<size_t>(slots), limit, err, 0)) {
          std::fprintf(stderr, "FAIL: experts() after OEA R=%d: %s\n", R, err.c_str());
          return false;
        }
        cudaDeviceSynchronize();
        std::vector<float> got(static_cast<size_t>(R) * H);
        cudaMemcpy(got.data(), dOut, got.size() * 4, cudaMemcpyDeviceToHost);

        std::vector<float> ref(static_cast<size_t>(R) * H, 0.0f);
        for (int r = 0; r < R; ++r) {
          std::vector<float> xr(H);
          for (int k = 0; k < H; ++k) xr[k] = bf2f(hX[static_cast<size_t>(r) * H + k]);
          for (int s = 0; s < top_k; ++s) {
            int e = gotPick[static_cast<size_t>(r) * slots + s];
            if (e < 0 || e >= E) continue;
            float wt = gotWts[static_cast<size_t>(r) * slots + s];
            std::vector<float> act(W);
            for (int j = 0; j < W; ++j) {
              double g = 0.0, u = 0.0;
              for (int k = 0; k < H; ++k) {
                uint8_t b1 = hW1[(e * W + j) * (H / 2) + (k >> 1)];
                uint8_t b3 = hW3[(e * W + j) * (H / 2) + (k >> 1)];
                float w1 = host_e2m1((k & 1) ? (b1 >> 4) : (b1 & 15)) *
                           host_ue8m0(hS1[(e * W + j) * (H / 32) + (k >> 5)]);
                float w3 = host_e2m1((k & 1) ? (b3 >> 4) : (b3 & 15)) *
                           host_ue8m0(hS3[(e * W + j) * (H / 32) + (k >> 5)]);
                g += xr[k] * w1;
                u += xr[k] * w3;
              }
              float gc = std::min(static_cast<float>(g), limit);
              float uc = std::clamp(static_cast<float>(u), -limit, limit);
              act[j] = bf2f(f2bf((gc / (1.0f + std::exp(-gc))) * uc * wt));
            }
            for (int h = 0; h < H; ++h) {
              double acc = 0.0;
              for (int j = 0; j < W; ++j) {
                uint8_t b2 = hW2[(e * H + h) * (W / 2) + (j >> 1)];
                float w2 = host_e2m1((j & 1) ? (b2 >> 4) : (b2 & 15)) *
                           host_ue8m0(hS2[(e * H + h) * (W / 32) + (j >> 5)]);
                acc += act[j] * w2;
              }
              ref[static_cast<size_t>(r) * H + h] += static_cast<float>(acc);
            }
          }
        }
        float ma = 0.0f;
        const double db = sqnr_db(ref, got, ma);
        std::printf("[OEA Prune + Experts] R=%2d: SQNR=%.2f dB max_abs=%.6f\n", R, db, ma);
        cudaFree(dX); cudaFree(dOut); cudaFree(dScr);
        if (!all_finite(got) || db < 50.0) {
          std::fprintf(stderr, "FAIL: OEA experts R=%d SQNR=%.2f (<50)\n", R, db);
          return false;
        }
      }
      cudaFree(dPick);
      cudaFree(dWts);
    }
  }
  for (void* p : dev_w) cudaFree(p);
  return true;
}

bool run_prefill_dense_h32_mxfp4_linear_test(bf::dsv41::Dsv41NativeKernels& nk, std::mt19937& rng) {
  using namespace bf::dsv41;
  EnvGuard g_pf_dense("BLACKFOLD_DSV41_PREFILL_DENSE_FP4");
  g_pf_dense.set("1");
  std::normal_distribution<float> nd_w(0.0f, 0.05f);
  std::normal_distribution<float> nd_x(0.0f, 1.0f);
  std::string err;

  struct Shape {
    int N;
    int K;
  };
  const Shape shapes[] = {{1280, 5120}, {5120, 2048}, {5120, 576}};
  for (const auto& sh : shapes) {
    const int N = sh.N;
    const int K = sh.K;
    std::vector<float> hWf(static_cast<size_t>(N) * K);
    for (float& v : hWf) v = nd_w(rng);
    // Inject a zero block and an outlier element to verify zero-scale & H_32 outlier smoothing.
    for (int k = 0; k < 32; ++k) hWf[k] = 0.0f;
    hWf[static_cast<size_t>(64) * K + 37] = 0.75f;

    std::vector<uint8_t> hW, hS;
    host_pack_fp8_32x32(hWf, N, K, hW, hS);

    void *dW = nullptr, *dS = nullptr, *dPf4W = nullptr, *dPf4S = nullptr, *dWS = nullptr;
    cudaMalloc(&dW, hW.size());
    cudaMalloc(&dS, hS.size());
    cudaMalloc(&dPf4W, static_cast<size_t>(N) * (K / 2));
    cudaMalloc(&dPf4S, static_cast<size_t>(N) * (K / 32));
    cudaMalloc(&dWS, static_cast<size_t>(N) * K * 2);
    cudaMemcpy(dW, hW.data(), hW.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dS, hS.data(), hS.size(), cudaMemcpyHostToDevice);

    if (!Dsv41NativeKernels::quantize_fp8_32x32_to_mxfp4_h32_ue8m0(
            nullptr, reinterpret_cast<uint64_t>(dW), reinterpret_cast<uint64_t>(dS),
            reinterpret_cast<uint64_t>(dPf4W), reinterpret_cast<uint64_t>(dPf4S),
            static_cast<size_t>(N), static_cast<size_t>(K), err)) {
      std::fprintf(stderr, "FAIL: quantize_fp8_32x32_to_mxfp4_h32_ue8m0 (%dx%d): %s\n", N, K,
                   err.c_str());
      return false;
    }

    Dsv41Linear lin{};
    lin.words = reinterpret_cast<uint64_t>(dW);
    lin.scales = reinterpret_cast<uint64_t>(dS);
    lin.k = static_cast<uint32_t>(K);
    lin.n = static_cast<uint32_t>(N);
    lin.fmt = 1;
    lin.pf4_words = reinterpret_cast<uint64_t>(dPf4W);
    lin.pf4_scales = reinterpret_cast<uint64_t>(dPf4S);

    Dsv41Linear lin_fp8_only = lin;
    lin_fp8_only.pf4_words = 0;
    lin_fp8_only.pf4_scales = 0;

    for (int M : {128, 149, 512}) {
      std::vector<__nv_bfloat16> hX(static_cast<size_t>(M) * K);
      for (auto& v : hX) v = f2bf(nd_x(rng));
      hX[17 * K + 3] = f2bf(8.0f);  // activation outlier

      void *dX = nullptr, *dY = nullptr, *dY2 = nullptr, *dYref = nullptr;
      cudaMalloc(&dX, hX.size() * 2);
      cudaMalloc(&dY, static_cast<size_t>(M) * N * 4);
      cudaMalloc(&dY2, static_cast<size_t>(M) * N * 4);
      cudaMalloc(&dYref, static_cast<size_t>(M) * N * 4);
      cudaMemcpy(dX, hX.data(), hX.size() * 2, cudaMemcpyHostToDevice);

      for (int y_f32 : {0, 1}) {
        const Exl3DType y_dt = y_f32 ? Exl3DType::F32 : Exl3DType::BF16;

        // Exact FP8->BF16 cuBLAS reference via g_force_exact_moe
        Dsv41NativeKernels::set_force_exact_moe(true);
        if (!nk.linear(nullptr, lin, reinterpret_cast<uint64_t>(dX), K,
                       reinterpret_cast<uint64_t>(dYref), N, y_dt, static_cast<size_t>(M),
                       reinterpret_cast<uint64_t>(dWS), nullptr, err, false)) {
          Dsv41NativeKernels::set_force_exact_moe(false);
          std::fprintf(stderr, "FAIL: H32 linear exact ref failed: %s\n", err.c_str());
          return false;
        }
        Dsv41NativeKernels::set_force_exact_moe(false);

        // Fresh H_32 MXFP4 prefill dense GEMM (reuse_x_q8=false)
        if (!nk.linear(nullptr, lin, reinterpret_cast<uint64_t>(dX), K,
                       reinterpret_cast<uint64_t>(dY), N, y_dt, static_cast<size_t>(M),
                       reinterpret_cast<uint64_t>(dWS), nullptr, err, false)) {
          std::fprintf(stderr, "FAIL: H32 linear (reuse=false) failed: %s\n", err.c_str());
          return false;
        }
        // Reused H_32 activation buffer (reuse_x_q8=true) -> must be bit-identical
        if (!nk.linear(nullptr, lin, reinterpret_cast<uint64_t>(dX), K,
                       reinterpret_cast<uint64_t>(dY2), N, y_dt, static_cast<size_t>(M),
                       reinterpret_cast<uint64_t>(dWS), nullptr, err, true)) {
          std::fprintf(stderr, "FAIL: H32 linear (reuse=true) failed: %s\n", err.c_str());
          return false;
        }
        cudaDeviceSynchronize();

        auto fetch = [&](void* ptr) {
          std::vector<float> out(static_cast<size_t>(M) * N);
          if (y_f32) {
            cudaMemcpy(out.data(), ptr, out.size() * 4, cudaMemcpyDeviceToHost);
          } else {
            std::vector<__nv_bfloat16> tmp(out.size());
            cudaMemcpy(tmp.data(), ptr, tmp.size() * 2, cudaMemcpyDeviceToHost);
            for (size_t i = 0; i < out.size(); ++i) out[i] = bf2f(tmp[i]);
          }
          return out;
        };
        std::vector<float> ref = fetch(dYref);
        std::vector<float> got = fetch(dY);
        std::vector<float> got_reuse = fetch(dY2);

        float ma_reuse = 0.0f;
        for (size_t i = 0; i < got.size(); ++i) {
          ma_reuse = std::max(ma_reuse, std::fabs(got[i] - got_reuse[i]));
        }
        const double cos_v = cosine_sim(ref, got);
        float ma = 0.0f;
        const double db = sqnr_db(ref, got, ma);

        // Cross-format reuse safety: lin_fp8_only with reuse_x_q8=true immediately after Mxfp4H32
        // MUST detect kind mismatch and re-quantize to MXFP8 instead of reading stale H_32 buffer!
        if (!nk.linear(nullptr, lin_fp8_only, reinterpret_cast<uint64_t>(dX), K,
                       reinterpret_cast<uint64_t>(dY2), N, y_dt, static_cast<size_t>(M),
                       reinterpret_cast<uint64_t>(dWS), nullptr, err, true)) {
          std::fprintf(stderr, "FAIL: cross-format reuse safety failed: %s\n", err.c_str());
          return false;
        }
        // Re-verify exact fallback SQNR >= 50 dB
        Dsv41NativeKernels::set_force_exact_moe(true);
        if (!nk.linear(nullptr, lin, reinterpret_cast<uint64_t>(dX), K,
                       reinterpret_cast<uint64_t>(dY), N, y_dt, static_cast<size_t>(M),
                       reinterpret_cast<uint64_t>(dWS), nullptr, err, false)) {
          Dsv41NativeKernels::set_force_exact_moe(false);
          return false;
        }
        Dsv41NativeKernels::set_force_exact_moe(false);
        cudaDeviceSynchronize();
        std::vector<float> got_fp8_cross = fetch(dY2);
        std::vector<float> got_exact = fetch(dY);
        const double cos_cross = cosine_sim(ref, got_fp8_cross);
        float ma_ex = 0.0f;
        const double db_ex = sqnr_db(ref, got_exact, ma_ex);

        std::printf(
            "[Prefill-FP4 H32 Linear] N=%4d K=%4d M=%3d %s: cos=%.5f SQNR=%.2f dB "
            "reuse_diff=%.1e cross_fp8_cos=%.5f exact_SQNR=%.1f dB\n",
            N, K, M, y_f32 ? "F32 " : "BF16", cos_v, db, ma_reuse, cos_cross, db_ex);
        // Dual-4-bit (W4A4) E2M1 + power-of-2 UE8M0 1x32 on i.i.d. Gaussian X and W has
        // theoretical optimal SQNR ~16.0 dB / cos ~0.9877 (measured ~0.9875 / 16.04 dB).
        // Cross-format MXFP8 fallback has ~32.6 dB SQNR -> cos ~0.9997 (checked >= 0.995).
        if (!all_finite(got) || !all_finite(got_reuse) || !all_finite(got_fp8_cross) ||
            cos_v < 0.980 || ma_reuse > 0.0f || cos_cross < 0.995 || db_ex < 50.0) {
          std::fprintf(stderr,
                       "FAIL: Prefill-FP4 H32 Linear N=%d K=%d M=%d %s (cos=%.5f reuse=%.1e "
                       "cross=%.5f exact=%.1f)\n",
                       N, K, M, y_f32 ? "F32" : "BF16", cos_v, ma_reuse, cos_cross, db_ex);
          return false;
        }
      }
      cudaFree(dX);
      cudaFree(dY);
      cudaFree(dY2);
      cudaFree(dYref);
    }
    cudaFree(dW);
    cudaFree(dS);
    cudaFree(dPf4W);
    cudaFree(dPf4S);
    cudaFree(dWS);
  }
  return true;
}

bool run_prefill_w4a4_moe_and_h32_shared_test(bf::dsv41::Dsv41NativeKernels& nk,
                                              std::mt19937& rng) {
  using namespace bf::dsv41;
  EnvGuard g_pf_w4a4("BLACKFOLD_DSV41_PREFILL_W4A4");
  EnvGuard g_pf_dense("BLACKFOLD_DSV41_PREFILL_DENSE_FP4");
  g_pf_w4a4.set("1");
  g_pf_dense.set("1");

  const int E = 4, H = 512, W = 256, top_k = 4, slots = top_k + 1;
  const float limit = 10.0f;
  std::uniform_int_distribution<int> u8(0, 255), us(123, 127);
  std::normal_distribution<float> nd_w(0.0f, 0.05f);
  std::normal_distribution<float> nd_x(0.0f, 0.5f);
  std::string err;

  std::vector<uint8_t> hW1(E * W * (H / 2)), hS1(E * W * (H / 32));
  std::vector<uint8_t> hW3(E * W * (H / 2)), hS3(E * W * (H / 32));
  std::vector<uint8_t> hW2(E * H * (W / 2)), hS2(E * H * (W / 32));
  for (auto* v : {&hW1, &hW3, &hW2})
    for (auto& b : *v) b = static_cast<uint8_t>(u8(rng));
  for (auto* v : {&hS1, &hS3, &hS2})
    for (auto& b : *v) b = static_cast<uint8_t>(us(rng));

  std::vector<float> hSh1f(W * H), hSh3f(W * H), hSh2f(H * W);
  for (float& v : hSh1f) v = nd_w(rng);
  for (float& v : hSh3f) v = nd_w(rng);
  for (float& v : hSh2f) v = nd_w(rng);
  std::vector<uint8_t> hSh1, hShS1, hSh3, hShS3, hSh2, hShS2;
  host_pack_fp8_32x32(hSh1f, W, H, hSh1, hShS1);
  host_pack_fp8_32x32(hSh3f, W, H, hSh3, hShS3);
  host_pack_fp8_32x32(hSh2f, H, W, hSh2, hShS2);

  std::vector<void*> dev_a;
  auto up8 = [&](const std::vector<uint8_t>& v) -> uint64_t {
    void* p = nullptr;
    cudaMalloc(&p, v.size());
    cudaMemcpy(p, v.data(), v.size(), cudaMemcpyHostToDevice);
    dev_a.push_back(p);
    return reinterpret_cast<uint64_t>(p);
  };
  auto alloc_pf4 = [&](Dsv41Linear& lin) -> bool {
    void *q4 = nullptr, *s8 = nullptr;
    cudaMalloc(&q4, static_cast<size_t>(lin.n) * (lin.k / 2));
    cudaMalloc(&s8, static_cast<size_t>(lin.n) * (lin.k / 32));
    dev_a.push_back(q4);
    dev_a.push_back(s8);
    if (!Dsv41NativeKernels::quantize_fp8_32x32_to_mxfp4_h32_ue8m0(
            nullptr, lin.words, lin.scales, reinterpret_cast<uint64_t>(q4),
            reinterpret_cast<uint64_t>(s8), lin.n, lin.k, err)) {
      return false;
    }
    lin.pf4_words = reinterpret_cast<uint64_t>(q4);
    lin.pf4_scales = reinterpret_cast<uint64_t>(s8);
    return true;
  };

  Dsv41Experts ex{};
  ex.is_native = true;
  ex.count = static_cast<uint32_t>(E + 1);
  ex.dims = static_cast<uint32_t>(H);
  ex.width = static_cast<uint32_t>(W);
  ex.mxfp4_w1 = up8(hW1); ex.mxfp4_s1 = up8(hS1);
  ex.mxfp4_w3 = up8(hW3); ex.mxfp4_s3 = up8(hS3);
  ex.mxfp4_w2 = up8(hW2); ex.mxfp4_s2 = up8(hS2);
  ex.sh_w1 = {up8(hSh1), up8(hShS1), 0, 0, uint32_t(H), uint32_t(W), 0, 0, 1};
  ex.sh_w3 = {up8(hSh3), up8(hShS3), 0, 0, uint32_t(H), uint32_t(W), 0, 0, 1};
  ex.sh_w2 = {up8(hSh2), up8(hShS2), 0, 0, uint32_t(W), uint32_t(H), 0, 0, 1};
  if (!alloc_pf4(ex.sh_w1) || !alloc_pf4(ex.sh_w3) || !alloc_pf4(ex.sh_w2)) {
    std::fprintf(stderr, "FAIL: shared H32 pf4 quantize: %s\n", err.c_str());
    return false;
  }

  void* dWS = nullptr;
  cudaMalloc(&dWS, static_cast<size_t>(W) * H * 2);
  dev_a.push_back(dWS);

  for (int R : {149, 256, 293, 384}) {
    std::vector<__nv_bfloat16> hX(static_cast<size_t>(R) * H);
    for (auto& v : hX) v = f2bf(nd_x(rng));
    std::vector<int32_t> hPick(static_cast<size_t>(R) * slots);
    std::vector<float> hWts(static_cast<size_t>(R) * slots);
    for (int r = 0; r < R; ++r) {
      for (int s = 0; s < top_k; ++s) {
        hPick[static_cast<size_t>(r) * slots + s] =
            ((r == 7 || r == R - 1) && s == 1) ? -1 : ((r * 3 + s) % E);
        hWts[static_cast<size_t>(r) * slots + s] = 0.25f + 0.05f * static_cast<float>(s);
      }
      hPick[static_cast<size_t>(r) * slots + top_k] = E;
      hWts[static_cast<size_t>(r) * slots + top_k] = 1.0f;
    }

    void *dX = nullptr, *dPick = nullptr, *dWts = nullptr, *dOut = nullptr, *dScr = nullptr;
    cudaMalloc(&dX, hX.size() * 2);
    cudaMalloc(&dPick, hPick.size() * 4);
    cudaMalloc(&dWts, hWts.size() * 4);
    cudaMalloc(&dOut, static_cast<size_t>(R) * H * 4);
    cudaMalloc(&dScr, static_cast<size_t>(R) * slots * W * 2);
    cudaMemcpy(dX, hX.data(), hX.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dPick, hPick.data(), hPick.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dWts, hWts.data(), hWts.size() * 4, cudaMemcpyHostToDevice);

    // Exact BF16 TC reference
    Dsv41NativeKernels::set_force_exact_moe(true);
    cudaMemset(dOut, 0x42, static_cast<size_t>(R) * H * 4);
    if (!nk.experts(nullptr, ex, reinterpret_cast<uint64_t>(dX), H,
                    reinterpret_cast<uint64_t>(dPick), reinterpret_cast<uint64_t>(dWts),
                    reinterpret_cast<uint64_t>(dOut), reinterpret_cast<uint64_t>(dScr),
                    static_cast<size_t>(R), slots, limit, err, reinterpret_cast<uint64_t>(dWS))) {
      Dsv41NativeKernels::set_force_exact_moe(false);
      std::fprintf(stderr, "FAIL: Cycle3 MoE exact ref R=%d failed: %s\n", R, err.c_str());
      return false;
    }
    Dsv41NativeKernels::set_force_exact_moe(false);
    cudaDeviceSynchronize();
    std::vector<float> ref(static_cast<size_t>(R) * H);
    cudaMemcpy(ref.data(), dOut, ref.size() * 4, cudaMemcpyDeviceToHost);

    // Cycle 4 path (R=149 -> kPrefillBM=32 TC routed + H32 shared; R>=256 -> BM=256 ldmatrix W4A4 routed + H32 shared)
    cudaMemset(dOut, 0x42, static_cast<size_t>(R) * H * 4);
    if (!nk.experts(nullptr, ex, reinterpret_cast<uint64_t>(dX), H,
                    reinterpret_cast<uint64_t>(dPick), reinterpret_cast<uint64_t>(dWts),
                    reinterpret_cast<uint64_t>(dOut), reinterpret_cast<uint64_t>(dScr),
                    static_cast<size_t>(R), slots, limit, err, reinterpret_cast<uint64_t>(dWS))) {
      std::fprintf(stderr, "FAIL: Cycle4 W4A4-BM256+H32 MoE R=%d failed: %s\n", R, err.c_str());
      return false;
    }
    cudaDeviceSynchronize();
    std::vector<float> got(static_cast<size_t>(R) * H);
    cudaMemcpy(got.data(), dOut, got.size() * 4, cudaMemcpyDeviceToHost);

    // Exact fallback check
    Dsv41NativeKernels::set_force_exact_moe(true);
    cudaMemset(dOut, 0x42, static_cast<size_t>(R) * H * 4);
    if (!nk.experts(nullptr, ex, reinterpret_cast<uint64_t>(dX), H,
                    reinterpret_cast<uint64_t>(dPick), reinterpret_cast<uint64_t>(dWts),
                    reinterpret_cast<uint64_t>(dOut), reinterpret_cast<uint64_t>(dScr),
                    static_cast<size_t>(R), slots, limit, err, reinterpret_cast<uint64_t>(dWS))) {
      Dsv41NativeKernels::set_force_exact_moe(false);
      return false;
    }
    Dsv41NativeKernels::set_force_exact_moe(false);
    cudaDeviceSynchronize();
    std::vector<float> got_exact(static_cast<size_t>(R) * H);
    cudaMemcpy(got_exact.data(), dOut, got_exact.size() * 4, cudaMemcpyDeviceToHost);

    const double cos_v = cosine_sim(ref, got);
    float ma = 0.0f, ma_ex = 0.0f;
    const double db = sqnr_db(ref, got, ma);
    const double db_ex = sqnr_db(ref, got_exact, ma_ex);
    const double min_cos = (R < 256) ? 0.985 : 0.960;
    std::printf(
        "[Cycle5 %s + H32 Shared] R=%3d (H=%d W=%d): cos=%.5f SQNR=%.2f dB exact_SQNR=%.1f dB\n",
        (R < 256) ? "TC-BM32" : "W4A4-BK128", R, H, W, cos_v, db, db_ex);

    cudaFree(dX);
    cudaFree(dPick);
    cudaFree(dWts);
    cudaFree(dOut);
    cudaFree(dScr);
    if (!all_finite(got) || cos_v < min_cos || db_ex < 50.0) {
      std::fprintf(stderr, "FAIL: Cycle5 MoE R=%d cos=%.5f (<%.3f) exact_SQNR=%.1f\n", R, cos_v,
                   min_cos, db_ex);
      return false;
    }
  }

  for (void* p : dev_a) cudaFree(p);

  // Exact TP=4 DSV4.1 K%128==64 tail-pad check: H=5120, W=576 (576 % 128 == 64!), top_k=6, R=293
  {
    const int E2 = 4, H2 = 5120, W2 = 576, top_k2 = 6, slots2 = top_k2 + 1, R2 = 293;
    std::vector<uint8_t> w1(static_cast<size_t>(E2) * W2 * (H2 / 2)),
        s1(static_cast<size_t>(E2) * W2 * (H2 / 32));
    std::vector<uint8_t> w3(static_cast<size_t>(E2) * W2 * (H2 / 2)),
        s3(static_cast<size_t>(E2) * W2 * (H2 / 32));
    std::vector<uint8_t> w2(static_cast<size_t>(E2) * H2 * (W2 / 2)),
        s2(static_cast<size_t>(E2) * H2 * (W2 / 32));
    for (auto* v : {&w1, &w3, &w2})
      for (auto& b : *v) b = static_cast<uint8_t>(u8(rng));
    for (auto* v : {&s1, &s3, &s2})
      for (auto& b : *v) b = static_cast<uint8_t>(us(rng));

    std::vector<float> sh1f(static_cast<size_t>(W2) * H2), sh3f(static_cast<size_t>(W2) * H2),
        sh2f(static_cast<size_t>(H2) * W2);
    for (float& v : sh1f) v = nd_w(rng);
    for (float& v : sh3f) v = nd_w(rng);
    for (float& v : sh2f) v = nd_w(rng);
    std::vector<uint8_t> sh1, shs1, sh3, shs3, sh2, shs2;
    host_pack_fp8_32x32(sh1f, W2, H2, sh1, shs1);
    host_pack_fp8_32x32(sh3f, W2, H2, sh3, shs3);
    host_pack_fp8_32x32(sh2f, H2, W2, sh2, shs2);

    std::vector<void*> dev2;
    auto up8_2 = [&](const std::vector<uint8_t>& v) -> uint64_t {
      void* p = nullptr;
      cudaMalloc(&p, v.size());
      cudaMemcpy(p, v.data(), v.size(), cudaMemcpyHostToDevice);
      dev2.push_back(p);
      return reinterpret_cast<uint64_t>(p);
    };
    auto alloc_pf4_2 = [&](Dsv41Linear& lin) -> bool {
      void *q4 = nullptr, *s8 = nullptr;
      cudaMalloc(&q4, static_cast<size_t>(lin.n) * (lin.k / 2));
      cudaMalloc(&s8, static_cast<size_t>(lin.n) * (lin.k / 32));
      dev2.push_back(q4);
      dev2.push_back(s8);
      if (!Dsv41NativeKernels::quantize_fp8_32x32_to_mxfp4_h32_ue8m0(
              nullptr, lin.words, lin.scales, reinterpret_cast<uint64_t>(q4),
              reinterpret_cast<uint64_t>(s8), lin.n, lin.k, err)) {
        return false;
      }
      lin.pf4_words = reinterpret_cast<uint64_t>(q4);
      lin.pf4_scales = reinterpret_cast<uint64_t>(s8);
      return true;
    };

    Dsv41Experts ex2{};
    ex2.is_native = true;
    ex2.count = static_cast<uint32_t>(E2 + 1);
    ex2.dims = static_cast<uint32_t>(H2);
    ex2.width = static_cast<uint32_t>(W2);
    ex2.mxfp4_w1 = up8_2(w1); ex2.mxfp4_s1 = up8_2(s1);
    ex2.mxfp4_w3 = up8_2(w3); ex2.mxfp4_s3 = up8_2(s3);
    ex2.mxfp4_w2 = up8_2(w2); ex2.mxfp4_s2 = up8_2(s2);
    ex2.sh_w1 = {up8_2(sh1), up8_2(shs1), 0, 0, uint32_t(H2), uint32_t(W2), 0, 0, 1};
    ex2.sh_w3 = {up8_2(sh3), up8_2(shs3), 0, 0, uint32_t(H2), uint32_t(W2), 0, 0, 1};
    ex2.sh_w2 = {up8_2(sh2), up8_2(shs2), 0, 0, uint32_t(W2), uint32_t(H2), 0, 0, 1};
    if (!alloc_pf4_2(ex2.sh_w1) || !alloc_pf4_2(ex2.sh_w3) || !alloc_pf4_2(ex2.sh_w2)) {
      std::fprintf(stderr, "FAIL: H=5120 W=576 shared H32 pf4 quantize: %s\n", err.c_str());
      return false;
    }

    std::vector<__nv_bfloat16> hX(static_cast<size_t>(R2) * H2);
    for (auto& v : hX) v = f2bf(nd_x(rng) * 0.25f);
    std::vector<int32_t> hPick(static_cast<size_t>(R2) * slots2);
    std::vector<float> hWts(static_cast<size_t>(R2) * slots2);
    for (int r = 0; r < R2; ++r) {
      for (int s = 0; s < top_k2; ++s) {
        hPick[static_cast<size_t>(r) * slots2 + s] = (r == 11 && s == 3) ? -1 : ((r + s) % E2);
        hWts[static_cast<size_t>(r) * slots2 + s] = 1.0f / static_cast<float>(top_k2);
      }
      hPick[static_cast<size_t>(r) * slots2 + top_k2] = E2;
      hWts[static_cast<size_t>(r) * slots2 + top_k2] = 1.0f;
    }

    void *dX = nullptr, *dPick = nullptr, *dWts = nullptr, *dOut = nullptr, *dScr = nullptr,
         *dWS2 = nullptr;
    cudaMalloc(&dX, hX.size() * 2);
    cudaMalloc(&dPick, hPick.size() * 4);
    cudaMalloc(&dWts, hWts.size() * 4);
    cudaMalloc(&dOut, static_cast<size_t>(R2) * H2 * 4);
    cudaMalloc(&dScr, static_cast<size_t>(R2) * slots2 * W2 * 2);
    cudaMalloc(&dWS2, static_cast<size_t>(W2) * H2 * 2);
    cudaMemcpy(dX, hX.data(), hX.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dPick, hPick.data(), hPick.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dWts, hWts.data(), hWts.size() * 4, cudaMemcpyHostToDevice);

    Dsv41NativeKernels::set_force_exact_moe(true);
    cudaMemset(dOut, 0x42, static_cast<size_t>(R2) * H2 * 4);
    if (!nk.experts(nullptr, ex2, reinterpret_cast<uint64_t>(dX), H2,
                    reinterpret_cast<uint64_t>(dPick), reinterpret_cast<uint64_t>(dWts),
                    reinterpret_cast<uint64_t>(dOut), reinterpret_cast<uint64_t>(dScr),
                    static_cast<size_t>(R2), slots2, limit, err,
                    reinterpret_cast<uint64_t>(dWS2))) {
      Dsv41NativeKernels::set_force_exact_moe(false);
      std::fprintf(stderr, "FAIL: Cycle5 H=5120 W=576 exact ref failed: %s\n", err.c_str());
      return false;
    }
    Dsv41NativeKernels::set_force_exact_moe(false);
    cudaDeviceSynchronize();
    std::vector<float> ref(static_cast<size_t>(R2) * H2);
    cudaMemcpy(ref.data(), dOut, ref.size() * 4, cudaMemcpyDeviceToHost);

    cudaMemset(dOut, 0x42, static_cast<size_t>(R2) * H2 * 4);
    if (!nk.experts(nullptr, ex2, reinterpret_cast<uint64_t>(dX), H2,
                    reinterpret_cast<uint64_t>(dPick), reinterpret_cast<uint64_t>(dWts),
                    reinterpret_cast<uint64_t>(dOut), reinterpret_cast<uint64_t>(dScr),
                    static_cast<size_t>(R2), slots2, limit, err,
                    reinterpret_cast<uint64_t>(dWS2))) {
      std::fprintf(stderr, "FAIL: Cycle5 W4A4-BK128 H=5120 W=576 failed: %s\n", err.c_str());
      return false;
    }
    cudaDeviceSynchronize();
    std::vector<float> got(static_cast<size_t>(R2) * H2);
    cudaMemcpy(got.data(), dOut, got.size() * 4, cudaMemcpyDeviceToHost);

    const double cos_v = cosine_sim(ref, got);
    float ma = 0.0f;
    const double db = sqnr_db(ref, got, ma);
    std::printf(
        "[Cycle5 W4A4-BK128 + H32 Shared K%%128==64] R=%3d H=%d W=%d: cos=%.5f SQNR=%.2f dB\n",
        R2, H2, W2, cos_v, db);

    cudaFree(dX);
    cudaFree(dPick);
    cudaFree(dWts);
    cudaFree(dOut);
    cudaFree(dScr);
    cudaFree(dWS2);
    for (void* p : dev2) cudaFree(p);
    if (!all_finite(got) || cos_v < 0.960) {
      std::fprintf(stderr, "FAIL: Cycle5 H=5120 W=576 cos=%.5f (<0.960)\n", cos_v);
      return false;
    }
  }
  return true;
}

// Cycle 6 tests:
//   (a) experts(..., out_bf16=true) vs out_bf16=false for BOTH H32-MXFP4 shared (<false, true>)
//       and MXFP8 shared (<false, true>) at exact DeepSeek-V4.1 TP=4 dims (R=256, H=5120, W=576)
//       + safety guards (r < 256 and force_exact_moe == true rejected cleanly)
//   (b) launch_hc_fused_pre_tc(..., posted_bf16=true) bit-exact vs FP32 on BF16-rounded posted
//       for both b8 TC path (D=5120, rows=19) and generic fallback (D=260, rows=5)
//   (c) launch_hc_post_bf16 bit-exact vs launch_hc_post_world(world=1) for D=5120 and D=259
bool run_cycle6_bf16_moe_and_hc_tests(bf::dsv41::Dsv41NativeKernels& nk, std::mt19937& rng) {
  using namespace bf::dsv41;
  std::uniform_real_distribution<float> uf(-1.0f, 1.0f);
  std::uniform_int_distribution<int> u_byte(0, 255);
  std::string err;

  // (a) BF16 MoE output + BF16-accum shared expert (<false, true>) on SM120+
  int dev = 0, major = 0;
  if (cudaGetDevice(&dev) == cudaSuccess &&
      cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
      major >= 12) {
    const int E = 8, H = 5120, W = 576, top_k = 6, slots = 7, R = 256;
    const float limit = 10.0f;

    std::vector<uint8_t> w1(static_cast<size_t>(E) * W * (H / 2));
    std::vector<uint8_t> s1(static_cast<size_t>(E) * W * (H / 32));
    std::vector<uint8_t> w3(static_cast<size_t>(E) * W * (H / 2));
    std::vector<uint8_t> s3(static_cast<size_t>(E) * W * (H / 32));
    std::vector<uint8_t> w2(static_cast<size_t>(E) * H * (W / 2));
    std::vector<uint8_t> s2(static_cast<size_t>(E) * H * (W / 32));
    for (auto* v : {&w1, &w3, &w2})
      for (auto& b : *v) b = static_cast<uint8_t>(u_byte(rng));
    for (auto* v : {&s1, &s3, &s2})
      for (auto& b : *v) b = static_cast<uint8_t>(122 + (rng() % 4));

    std::vector<uint8_t> sh1(static_cast<size_t>(W) * H);
    std::vector<uint8_t> shs1(static_cast<size_t>(W / 32) * (H / 32));
    std::vector<uint8_t> sh3(static_cast<size_t>(W) * H);
    std::vector<uint8_t> shs3(static_cast<size_t>(W / 32) * (H / 32));
    std::vector<uint8_t> sh2(static_cast<size_t>(H) * W);
    std::vector<uint8_t> shs2(static_cast<size_t>(H / 32) * (W / 32));
    for (auto* v : {&sh1, &sh3, &sh2})
      for (auto& b : *v) {
        uint8_t x = static_cast<uint8_t>(u_byte(rng));
        if ((x & 0x7Fu) == 0x7Fu) x = 0;
        b = x;
      }
    for (auto* v : {&shs1, &shs3, &shs2})
      for (auto& b : *v) b = static_cast<uint8_t>(121 + (rng() % 3));

    std::vector<void*> dev_allocs;
    auto up = [&](const std::vector<uint8_t>& v) -> uint64_t {
      void* p = nullptr;
      cudaMalloc(&p, v.size());
      cudaMemcpy(p, v.data(), v.size(), cudaMemcpyHostToDevice);
      dev_allocs.push_back(p);
      return reinterpret_cast<uint64_t>(p);
    };
    auto alloc_dev = [&](size_t bytes) -> uint64_t {
      void* p = nullptr;
      cudaMalloc(&p, bytes);
      dev_allocs.push_back(p);
      return reinterpret_cast<uint64_t>(p);
    };

    Dsv41Experts ex{};
    ex.is_native = true;
    ex.count = static_cast<uint32_t>(E + 1);
    ex.dims = static_cast<uint32_t>(H);
    ex.width = static_cast<uint32_t>(W);
    ex.mxfp4_w1 = up(w1); ex.mxfp4_s1 = up(s1);
    ex.mxfp4_w3 = up(w3); ex.mxfp4_s3 = up(s3);
    ex.mxfp4_w2 = up(w2); ex.mxfp4_s2 = up(s2);
    ex.sh_w1 = {};
    ex.sh_w1.words = up(sh1);
    ex.sh_w1.scales = up(shs1);
    ex.sh_w1.k = static_cast<uint32_t>(H);
    ex.sh_w1.n = static_cast<uint32_t>(W);
    ex.sh_w1.fmt = 1;
    ex.sh_w1.pf4_words = alloc_dev(static_cast<size_t>(W) * (H / 2));
    ex.sh_w1.pf4_scales = alloc_dev(static_cast<size_t>(W) * (H / 32));

    ex.sh_w3 = {};
    ex.sh_w3.words = up(sh3);
    ex.sh_w3.scales = up(shs3);
    ex.sh_w3.k = static_cast<uint32_t>(H);
    ex.sh_w3.n = static_cast<uint32_t>(W);
    ex.sh_w3.fmt = 1;
    ex.sh_w3.pf4_words = alloc_dev(static_cast<size_t>(W) * (H / 2));
    ex.sh_w3.pf4_scales = alloc_dev(static_cast<size_t>(W) * (H / 32));

    ex.sh_w2 = {};
    ex.sh_w2.words = up(sh2);
    ex.sh_w2.scales = up(shs2);
    ex.sh_w2.k = static_cast<uint32_t>(W);
    ex.sh_w2.n = static_cast<uint32_t>(H);
    ex.sh_w2.fmt = 1;
    ex.sh_w2.pf4_words = alloc_dev(static_cast<size_t>(H) * (W / 2));
    ex.sh_w2.pf4_scales = alloc_dev(static_cast<size_t>(H) * (W / 32));
    if (!Dsv41NativeKernels::quantize_fp8_32x32_to_mxfp4_h32_ue8m0(
            nullptr, ex.sh_w1.words, ex.sh_w1.scales, ex.sh_w1.pf4_words, ex.sh_w1.pf4_scales, W, H,
            err) ||
        !Dsv41NativeKernels::quantize_fp8_32x32_to_mxfp4_h32_ue8m0(
            nullptr, ex.sh_w3.words, ex.sh_w3.scales, ex.sh_w3.pf4_words, ex.sh_w3.pf4_scales, W, H,
            err) ||
        !Dsv41NativeKernels::quantize_fp8_32x32_to_mxfp4_h32_ue8m0(
            nullptr, ex.sh_w2.words, ex.sh_w2.scales, ex.sh_w2.pf4_words, ex.sh_w2.pf4_scales, H, W,
            err)) {
      std::fprintf(stderr, "FAIL: Cycle6 quantize_fp8_32x32_to_mxfp4_h32_ue8m0: %s\n", err.c_str());
      for (void* p : dev_allocs) cudaFree(p);
      return false;
    }

    std::vector<__nv_bfloat16> hX(static_cast<size_t>(R) * H);
    for (auto& v : hX) v = f2bf(uf(rng));
    std::vector<int32_t> hPick(static_cast<size_t>(R) * slots);
    std::vector<float> hWts(static_cast<size_t>(R) * slots);
    for (int r = 0; r < R; ++r) {
      for (int s = 0; s < top_k; ++s) {
        hPick[r * slots + s] = (r * 3 + s) % E;
        hWts[r * slots + s] = 0.25f + 0.1f * static_cast<float>(s);
      }
      hPick[r * slots + top_k] = E;
      hWts[r * slots + top_k] = 1.0f;
    }

    const uint64_t dX = alloc_dev(hX.size() * 2);
    const uint64_t dPick = alloc_dev(hPick.size() * 4);
    const uint64_t dWts = alloc_dev(hWts.size() * 4);
    const uint64_t dOutF32 = alloc_dev(static_cast<size_t>(R) * H * 4);
    const uint64_t dOutBf16 = alloc_dev(static_cast<size_t>(R) * H * 2);
    const uint64_t dScr = alloc_dev(static_cast<size_t>(R) * slots * W * 2);
    cudaMemcpy(reinterpret_cast<void*>(dX), hX.data(), hX.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(reinterpret_cast<void*>(dPick), hPick.data(), hPick.size() * 4,
               cudaMemcpyHostToDevice);
    cudaMemcpy(reinterpret_cast<void*>(dWts), hWts.data(), hWts.size() * 4, cudaMemcpyHostToDevice);

    EnvGuard g_w4a4("BLACKFOLD_DSV41_PREFILL_W4A4");
    EnvGuard g_pf4("BLACKFOLD_DSV41_PREFILL_DENSE_FP4");
    g_w4a4.set("1");

    // Safety guards: r < 256 and force_exact_moe == true must be rejected cleanly
    if (Dsv41NativeKernels::supports_bf16_experts_out(ex, 64)) {
      std::fprintf(stderr, "FAIL: supports_bf16_experts_out(r=64) should be false\n");
      for (void* p : dev_allocs) cudaFree(p);
      return false;
    }
    if (nk.experts(nullptr, ex, dX, H, dPick, dWts, dOutBf16, dScr, 64, slots, limit, err, 0,
                   /*out_bf16=*/true)) {
      std::fprintf(stderr, "FAIL: experts(r=64, out_bf16=true) should fail cleanly\n");
      for (void* p : dev_allocs) cudaFree(p);
      return false;
    }
    Dsv41NativeKernels::set_force_exact_moe(true);
    const bool exact_allowed = Dsv41NativeKernels::supports_bf16_experts_out(ex, R);
    const bool exact_ran = nk.experts(nullptr, ex, dX, H, dPick, dWts, dOutBf16, dScr, R, slots,
                                      limit, err, 0, /*out_bf16=*/true);
    Dsv41NativeKernels::set_force_exact_moe(false);
    if (exact_allowed || exact_ran) {
      std::fprintf(stderr, "FAIL: force_exact_moe must disallow experts(out_bf16=true)\n");
      for (void* p : dev_allocs) cudaFree(p);
      return false;
    }

    for (const char* pf4_val : {"1", "0"}) {
      g_pf4.set(pf4_val);
      if (!Dsv41NativeKernels::supports_bf16_experts_out(ex, R)) {
        std::fprintf(stderr, "FAIL: supports_bf16_experts_out(R=%d, pf4=%s) expected true\n", R,
                     pf4_val);
        for (void* p : dev_allocs) cudaFree(p);
        return false;
      }
      if (!nk.experts(nullptr, ex, dX, H, dPick, dWts, dOutF32, dScr, R, slots, limit, err, 0,
                      /*out_bf16=*/false) ||
          !nk.experts(nullptr, ex, dX, H, dPick, dWts, dOutBf16, dScr, R, slots, limit, err, 0,
                      /*out_bf16=*/true)) {
        std::fprintf(stderr, "FAIL: Cycle6 experts(pf4=%s) failed: %s\n", pf4_val, err.c_str());
        for (void* p : dev_allocs) cudaFree(p);
        return false;
      }
      cudaDeviceSynchronize();
      std::vector<float> ref_f32(static_cast<size_t>(R) * H);
      std::vector<__nv_bfloat16> got_bf(static_cast<size_t>(R) * H);
      cudaMemcpy(ref_f32.data(), reinterpret_cast<const void*>(dOutF32), ref_f32.size() * 4,
                 cudaMemcpyDeviceToHost);
      cudaMemcpy(got_bf.data(), reinterpret_cast<const void*>(dOutBf16), got_bf.size() * 2,
                 cudaMemcpyDeviceToHost);
      std::vector<float> got_f32(ref_f32.size());
      for (size_t i = 0; i < got_f32.size(); ++i) got_f32[i] = bf2f(got_bf[i]);
      float ma = 0.0f;
      const double db = sqnr_db(ref_f32, got_f32, ma);
      const double cos_v = cosine_sim(ref_f32, got_f32);
      std::printf(
          "[Cycle6 MoE out_bf16 vs FP32] R=%d H=%d W=%d pf4_sh=%s: cos=%.6f SQNR=%.2f dB "
          "max_abs=%.4f\n",
          R, H, W, pf4_val, cos_v, db, ma);
      if (!all_finite(got_f32) || cos_v < 0.9999 || db < 42.0) {
        std::fprintf(stderr, "FAIL: Cycle6 MoE out_bf16 accuracy too low (cos=%.6f SQNR=%.2f)\n",
                     cos_v, db);
        for (void* p : dev_allocs) cudaFree(p);
        return false;
      }
    }
    for (void* p : dev_allocs) cudaFree(p);
  }

  // (b) launch_hc_fused_pre_tc(..., posted_bf16=true) bit-exact vs FP32 on BF16-rounded posted
  struct HcCase {
    size_t rows;
    size_t d;
    const char* name;
  };
  const HcCase hc_cases[] = {
      {19, 5120, "b8_tc_D5120"},
      {5, 260, "generic_D260"},
  };
  for (const auto& tc : hc_cases) {
    const size_t R = tc.rows, D = tc.d, wide = 4 * D;
    std::vector<__nv_bfloat16> hH(R * wide), hWhc(24 * wide), hNw(D), hPostBf(R * D);
    std::vector<float> hPostF32(R * D), hPreIn(R * 4), hPostIn(R * 4), hCombIn(R * 16);
    std::vector<float> hBase(24), hScale(3);
    for (auto& v : hH) v = f2bf(uf(rng));
    for (auto& v : hWhc) v = f2bf(uf(rng) * 0.25f);
    for (auto& v : hNw) v = f2bf(0.5f + 0.5f * uf(rng));
    for (size_t i = 0; i < R * D; ++i) {
      hPostBf[i] = f2bf(uf(rng));
      hPostF32[i] = bf2f(hPostBf[i]);
    }
    for (auto& v : hPreIn) v = 0.25f + 0.25f * std::fabs(uf(rng));
    for (auto& v : hPostIn) v = 0.5f + 0.5f * std::fabs(uf(rng));
    for (auto& v : hCombIn) v = 0.25f + 0.1f * std::fabs(uf(rng));
    for (auto& v : hBase) v = uf(rng) * 0.1f;
    for (auto& v : hScale) v = 0.05f + 0.05f * std::fabs(uf(rng));

    std::vector<void*> allocs;
    auto mk = [&](const void* src, size_t bytes) -> uint64_t {
      void* p = nullptr;
      cudaMalloc(&p, bytes);
      if (src) cudaMemcpy(p, src, bytes, cudaMemcpyHostToDevice);
      allocs.push_back(p);
      return reinterpret_cast<uint64_t>(p);
    };
    const uint64_t dH = mk(hH.data(), hH.size() * 2);
    const uint64_t dWhc = mk(hWhc.data(), hWhc.size() * 2);
    const uint64_t dNw = mk(hNw.data(), hNw.size() * 2);
    const uint64_t dPostF32 = mk(hPostF32.data(), hPostF32.size() * 4);
    const uint64_t dPostBf = mk(hPostBf.data(), hPostBf.size() * 2);
    const uint64_t dPreIn = mk(hPreIn.data(), hPreIn.size() * 4);
    const uint64_t dPostIn = mk(hPostIn.data(), hPostIn.size() * 4);
    const uint64_t dCombIn = mk(hCombIn.data(), hCombIn.size() * 4);
    const uint64_t dBase = mk(hBase.data(), hBase.size() * 4);
    const uint64_t dScale = mk(hScale.data(), hScale.size() * 4);
    const uint64_t dWs = mk(nullptr, R * 32 * 4);

    const uint64_t dHOut0 = mk(nullptr, hH.size() * 2), dHOut1 = mk(nullptr, hH.size() * 2);
    const uint64_t dXOut0 = mk(nullptr, R * D * 2), dXOut1 = mk(nullptr, R * D * 2);
    const uint64_t dPre0 = mk(nullptr, R * 4 * 4), dPre1 = mk(nullptr, R * 4 * 4);
    const uint64_t dPo0 = mk(nullptr, R * 4 * 4), dPo1 = mk(nullptr, R * 4 * 4);
    const uint64_t dCo0 = mk(nullptr, R * 16 * 4), dCo1 = mk(nullptr, R * 16 * 4);

    const int rc0 = launch_hc_fused_pre_tc(dH, dHOut0, true, dPostF32, dWhc, dScale, dBase, dPreIn,
                                           dPostIn, dCombIn, dNw, dXOut0, dPre0, dPo0, dCo0, dWs, R,
                                           D, 4, 1e-6f, 1e-6f, nullptr, /*posted_bf16=*/false);
    const int rc1 = launch_hc_fused_pre_tc(dH, dHOut1, true, dPostBf, dWhc, dScale, dBase, dPreIn,
                                           dPostIn, dCombIn, dNw, dXOut1, dPre1, dPo1, dCo1, dWs, R,
                                           D, 4, 1e-6f, 1e-6f, nullptr, /*posted_bf16=*/true);
    cudaDeviceSynchronize();

    auto check_eq_u16 = [&](uint64_t a, uint64_t b, size_t n) {
      std::vector<uint16_t> va(n), vb(n);
      cudaMemcpy(va.data(), reinterpret_cast<const void*>(a), n * 2, cudaMemcpyDeviceToHost);
      cudaMemcpy(vb.data(), reinterpret_cast<const void*>(b), n * 2, cudaMemcpyDeviceToHost);
      return va == vb;
    };
    auto check_eq_f32 = [&](uint64_t a, uint64_t b, size_t n) {
      std::vector<float> va(n), vb(n);
      cudaMemcpy(va.data(), reinterpret_cast<const void*>(a), n * 4, cudaMemcpyDeviceToHost);
      cudaMemcpy(vb.data(), reinterpret_cast<const void*>(b), n * 4, cudaMemcpyDeviceToHost);
      return va == vb;
    };
    const bool eq = (rc0 == 0 && rc1 == 0) && check_eq_u16(dHOut0, dHOut1, hH.size()) &&
                    check_eq_u16(dXOut0, dXOut1, R * D) && check_eq_f32(dPre0, dPre1, R * 4) &&
                    check_eq_f32(dPo0, dPo1, R * 4) && check_eq_f32(dCo0, dCo1, R * 16);
    std::printf("[Cycle6 hc_fused_pre_tc posted_bf16 %s] rc=(%d,%d) bit_exact=%d\n", tc.name, rc0,
                rc1, eq ? 1 : 0);
    for (void* p : allocs) cudaFree(p);
    if (!eq) {
      std::fprintf(stderr, "FAIL: Cycle6 hc_fused_pre_tc posted_bf16 mismatch on %s\n", tc.name);
      return false;
    }
  }

  // (c) launch_hc_post_bf16 bit-exact vs launch_hc_post_world(world=1) for vec4 & scalar paths
  for (size_t D : {size_t(5120), size_t(259)}) {
    const size_t R = 7;
    std::vector<__nv_bfloat16> hH(R * 4 * D), hSumBf(R * D);
    std::vector<float> hSumF32(R * D), hPost(R * 4), hComb(R * 16);
    for (auto& v : hH) v = f2bf(uf(rng));
    for (size_t i = 0; i < R * D; ++i) {
      hSumBf[i] = f2bf(uf(rng));
      hSumF32[i] = bf2f(hSumBf[i]);
    }
    for (auto& v : hPost) v = uf(rng);
    for (auto& v : hComb) v = uf(rng);

    void *dH = nullptr, *dSF = nullptr, *dSB = nullptr, *dP = nullptr, *dC = nullptr,
         *dO0 = nullptr, *dO1 = nullptr;
    cudaMalloc(&dH, hH.size() * 2);
    cudaMalloc(&dSF, hSumF32.size() * 4);
    cudaMalloc(&dSB, hSumBf.size() * 2);
    cudaMalloc(&dP, hPost.size() * 4);
    cudaMalloc(&dC, hComb.size() * 4);
    cudaMalloc(&dO0, hH.size() * 2);
    cudaMalloc(&dO1, hH.size() * 2);
    cudaMemcpy(dH, hH.data(), hH.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dSF, hSumF32.data(), hSumF32.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dSB, hSumBf.data(), hSumBf.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dP, hPost.data(), hPost.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dC, hComb.data(), hComb.size() * 4, cudaMemcpyHostToDevice);

    const int rc0 = launch_hc_post_world(
        reinterpret_cast<uint64_t>(dSF), reinterpret_cast<uint64_t>(dH),
        reinterpret_cast<uint64_t>(dP), reinterpret_cast<uint64_t>(dC),
        reinterpret_cast<uint64_t>(dO0), 1, R, D, nullptr);
    const int rc1 = launch_hc_post_bf16(
        reinterpret_cast<uint64_t>(dSB), reinterpret_cast<uint64_t>(dH),
        reinterpret_cast<uint64_t>(dP), reinterpret_cast<uint64_t>(dC),
        reinterpret_cast<uint64_t>(dO1), R, D, nullptr);
    cudaDeviceSynchronize();
    std::vector<uint16_t> o0(hH.size()), o1(hH.size());
    cudaMemcpy(o0.data(), dO0, hH.size() * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(o1.data(), dO1, hH.size() * 2, cudaMemcpyDeviceToHost);
    const bool eq = (rc0 == 0 && rc1 == 0 && o0 == o1);
    std::printf("[Cycle6 hc_post_bf16 D=%zu] rc=(%d,%d) bit_exact=%d\n", D, rc0, rc1, eq ? 1 : 0);
    cudaFree(dH); cudaFree(dSF); cudaFree(dSB); cudaFree(dP); cudaFree(dC);
    cudaFree(dO0); cudaFree(dO1);
    if (!eq) {
      std::fprintf(stderr, "FAIL: Cycle6 hc_post_bf16 mismatch on D=%zu\n", D);
      return false;
    }
  }
  return true;
}

bool run_cycle7_w2_direct_and_sparse_attn_tests(bf::dsv41::Dsv41NativeKernels& nk,
                                                std::mt19937& rng) {
  using namespace bf::dsv41;
  int dev = 0, major = 0;
  if (cudaGetDevice(&dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
    return true;
  }
  std::uniform_real_distribution<float> uf(-0.8f, 0.8f);
  std::uniform_int_distribution<int> u8(0, 255), us(124, 128), us_fp8(118, 122);
  std::string err;

  // 7a. Pillar 1: L2-resident direct-accumulate W4A4 prefill MoE W2 (out_bf16=true)
  //     Tests W%128==64 (W=192), H=512, R=256, pick=-1 masking, shared H32-FP4, shared MXFP8,
  //     and no-shared paths against BLACKFOLD_DSV41_W2_DIRECT_BF16=0 pair+reduce path.
  if (major >= 12) {
    const int E = 4, H = 512, W = 192, top_k = 6, R = 256, slots = top_k + 1;
    const float limit = 10.0f;
    std::vector<uint8_t> hW1(E * W * (H / 2)), hS1(E * W * (H / 32));
    std::vector<uint8_t> hW3(E * W * (H / 2)), hS3(E * W * (H / 32));
    std::vector<uint8_t> hW2(E * H * (W / 2)), hS2(E * H * (W / 32));
    std::vector<uint8_t> hSh1(W * H), hShS1((W / 32) * (H / 32));
    std::vector<uint8_t> hSh3(W * H), hShS3((W / 32) * (H / 32));
    std::vector<uint8_t> hSh2(H * W), hShS2((H / 32) * (W / 32));
    for (auto* v : {&hW1, &hW3, &hW2})
      for (auto& b : *v) b = static_cast<uint8_t>(u8(rng));
    for (auto* v : {&hS1, &hS3, &hS2})
      for (auto& b : *v) b = static_cast<uint8_t>(us(rng));
    for (auto* v : {&hShS1, &hShS3, &hShS2})
      for (auto& b : *v) b = static_cast<uint8_t>(us_fp8(rng));
    for (auto* v : {&hSh1, &hSh3, &hSh2})
      for (auto& b : *v) {
        uint8_t x = static_cast<uint8_t>(u8(rng));
        if ((x & 0x7Fu) == 0x7Fu) x = 0x38;
        b = x;
      }

    std::vector<__nv_bfloat16> hX(R * H);
    for (auto& v : hX) v = f2bf(uf(rng));
    std::vector<int32_t> hPick(R * slots);
    std::vector<float> hWts(R * slots);
    for (int r = 0; r < R; ++r) {
      for (int s = 0; s < top_k; ++s) {
        hPick[r * slots + s] = (r == 7 && s == 3) ? -1 : ((r * 3 + s) % E);
        hWts[r * slots + s] = 0.15f + 0.04f * static_cast<float>(s);
      }
      hPick[r * slots + top_k] = E;
      hWts[r * slots + top_k] = 1.0f;
    }

    std::vector<void*> dev_a;
    auto up8 = [&](const std::vector<uint8_t>& v) -> uint64_t {
      void* p = nullptr;
      cudaMalloc(&p, v.size());
      cudaMemcpy(p, v.data(), v.size(), cudaMemcpyHostToDevice);
      dev_a.push_back(p);
      return reinterpret_cast<uint64_t>(p);
    };
    auto alloc_dev = [&](size_t bytes) -> uint64_t {
      void* p = nullptr;
      cudaMalloc(&p, bytes);
      dev_a.push_back(p);
      return reinterpret_cast<uint64_t>(p);
    };

    const uint64_t dSh1W = up8(hSh1), dSh1S = up8(hShS1);
    const uint64_t dSh3W = up8(hSh3), dSh3S = up8(hShS3);
    const uint64_t dSh2W = up8(hSh2), dSh2S = up8(hShS2);
    const uint64_t dPf1W = alloc_dev(W * (H / 2)), dPf1S = alloc_dev(W * (H / 32));
    const uint64_t dPf3W = alloc_dev(W * (H / 2)), dPf3S = alloc_dev(W * (H / 32));
    const uint64_t dPf2W = alloc_dev(H * (W / 2)), dPf2S = alloc_dev(H * (W / 32));
    if (!Dsv41NativeKernels::quantize_fp8_32x32_to_mxfp4_h32_ue8m0(nullptr, dSh1W, dSh1S, dPf1W,
                                                                   dPf1S, W, H, err) ||
        !Dsv41NativeKernels::quantize_fp8_32x32_to_mxfp4_h32_ue8m0(nullptr, dSh3W, dSh3S, dPf3W,
                                                                   dPf3S, W, H, err) ||
        !Dsv41NativeKernels::quantize_fp8_32x32_to_mxfp4_h32_ue8m0(nullptr, dSh2W, dSh2S, dPf2W,
                                                                   dPf2S, H, W, err)) {
      std::fprintf(stderr, "FAIL: Cycle7 shared H32 quant failed: %s\n", err.c_str());
      for (void* p : dev_a) cudaFree(p);
      return false;
    }

    Dsv41Experts ex_full{};
    ex_full.is_native = true;
    ex_full.count = E + 1;
    ex_full.dims = H;
    ex_full.width = W;
    ex_full.mxfp4_w1 = up8(hW1); ex_full.mxfp4_s1 = up8(hS1);
    ex_full.mxfp4_w3 = up8(hW3); ex_full.mxfp4_s3 = up8(hS3);
    ex_full.mxfp4_w2 = up8(hW2); ex_full.mxfp4_s2 = up8(hS2);
    ex_full.sh_w1.words = dSh1W; ex_full.sh_w1.scales = dSh1S;
    ex_full.sh_w1.k = H; ex_full.sh_w1.n = W; ex_full.sh_w1.fmt = 1;
    ex_full.sh_w1.pf4_words = dPf1W; ex_full.sh_w1.pf4_scales = dPf1S;
    ex_full.sh_w3.words = dSh3W; ex_full.sh_w3.scales = dSh3S;
    ex_full.sh_w3.k = H; ex_full.sh_w3.n = W; ex_full.sh_w3.fmt = 1;
    ex_full.sh_w3.pf4_words = dPf3W; ex_full.sh_w3.pf4_scales = dPf3S;
    ex_full.sh_w2.words = dSh2W; ex_full.sh_w2.scales = dSh2S;
    ex_full.sh_w2.k = W; ex_full.sh_w2.n = H; ex_full.sh_w2.fmt = 1;
    ex_full.sh_w2.pf4_words = dPf2W; ex_full.sh_w2.pf4_scales = dPf2S;

    Dsv41Experts ex_nosh = ex_full;
    ex_nosh.sh_w1 = Dsv41Linear{};
    ex_nosh.sh_w3 = Dsv41Linear{};
    ex_nosh.sh_w2 = Dsv41Linear{};

    const uint64_t dX = alloc_dev(hX.size() * 2);
    const uint64_t dPick = alloc_dev(hPick.size() * 4);
    const uint64_t dWts = alloc_dev(hWts.size() * 4);
    const uint64_t dOutPair = alloc_dev(R * H * 2);
    const uint64_t dOutDir = alloc_dev(R * H * 2);
    const uint64_t dScr = alloc_dev(R * slots * W * 2);
    const uint64_t dWS = alloc_dev(W * H * 2);
    cudaMemcpy(reinterpret_cast<void*>(dX), hX.data(), hX.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(reinterpret_cast<void*>(dPick), hPick.data(), hPick.size() * 4,
               cudaMemcpyHostToDevice);
    cudaMemcpy(reinterpret_cast<void*>(dWts), hWts.data(), hWts.size() * 4, cudaMemcpyHostToDevice);

    EnvGuard g_w4a4("BLACKFOLD_DSV41_PREFILL_W4A4");
    EnvGuard g_pf4("BLACKFOLD_DSV41_PREFILL_DENSE_FP4");
    EnvGuard g_dir("BLACKFOLD_DSV41_W2_DIRECT_BF16");
    EnvGuard g_cg("BLACKFOLD_DSV41_W2_COL_GROUP");
    g_w4a4.set("1");

    struct DirectCase {
      const char* name;
      const Dsv41Experts* ex;
      const char* pf4_val;
    };
    const DirectCase dcases[] = {
        {"sh_h32_fp4", &ex_full, "1"},
        {"sh_mxfp8", &ex_full, "0"},
        {"no_shared", &ex_nosh, "0"},
    };
    for (const auto& dc : dcases) {
      g_pf4.set(dc.pf4_val);
      cudaMemset(reinterpret_cast<void*>(dOutPair), 0x42, R * H * 2);

      g_dir.set("0");
      if (!nk.experts(nullptr, *dc.ex, dX, H, dPick, dWts, dOutPair, dScr, R, slots, limit, err,
                      dWS, true)) {
        std::fprintf(stderr, "FAIL: Cycle8 W2 pair (%s) failed: %s\n", dc.name, err.c_str());
        for (void* p : dev_a) cudaFree(p);
        return false;
      }
      cudaDeviceSynchronize();
      std::vector<__nv_bfloat16> b_pair(R * H);
      cudaMemcpy(b_pair.data(), reinterpret_cast<const void*>(dOutPair), R * H * 2,
                 cudaMemcpyDeviceToHost);
      std::vector<float> f_pair(R * H);
      for (size_t i = 0; i < f_pair.size(); ++i) f_pair[i] = bf2f(b_pair[i]);

      g_dir.set("1");
      for (const char* cg_str : {"1", "2", "4"}) {
        g_cg.set(cg_str);
        cudaMemset(reinterpret_cast<void*>(dOutDir), 0x42, R * H * 2);
        if (!nk.experts(nullptr, *dc.ex, dX, H, dPick, dWts, dOutDir, dScr, R, slots, limit, err,
                        dWS, true)) {
          std::fprintf(stderr, "FAIL: Cycle8 W2 direct (%s cg=%s) failed: %s\n", dc.name, cg_str,
                       err.c_str());
          for (void* p : dev_a) cudaFree(p);
          return false;
        }
        cudaDeviceSynchronize();

        std::vector<__nv_bfloat16> b_dir(R * H);
        cudaMemcpy(b_dir.data(), reinterpret_cast<const void*>(dOutDir), R * H * 2,
                   cudaMemcpyDeviceToHost);
        std::vector<float> f_dir(R * H);
        bool all_fin = true;
        for (size_t i = 0; i < f_dir.size(); ++i) {
          f_dir[i] = bf2f(b_dir[i]);
          if (!std::isfinite(f_dir[i])) all_fin = false;
        }
        float ma = 0.0f;
        const double db = sqnr_db(f_pair, f_dir, ma);
        const double cs = cosine_sim(f_pair, f_dir);
        std::printf("[Cycle8 W2-Direct %s cg=%s] SQNR=%.2f dB cos=%.6f max_abs=%.5f finite=%d\n",
                    dc.name, cg_str, db, cs, ma, all_fin ? 1 : 0);
        if (!all_fin || cs < 0.9999 || db < 44.0) {
          std::fprintf(stderr, "FAIL: Cycle8 W2-Direct (%s cg=%s) SQNR=%.2f cos=%.6f\n", dc.name,
                       cg_str, db, cs);
          for (void* p : dev_a) cudaFree(p);
          return false;
        }
      }
    }
    for (void* p : dev_a) cudaFree(p);
  }

  // 7b. Pillar 2: Native 8-Warp Split-D Tensor-Core Sparse Attention Prefill + Fused Inverse RoPE
  if (major >= 8) {
    const int rows = 19, hl = 16, h_stride = 32, hd = 512, rd = 64, win = 128;
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    const int max_pos = 300;
    const int n_comp = 96;

    std::vector<__nv_bfloat16> hQ(rows * h_stride * hd, f2bf(0.0f));
    for (int r = 0; r < rows; ++r)
      for (int h = 0; h < hl; ++h)
        for (int d = 0; d < hd; ++d)
          hQ[(r * h_stride + h) * hd + d] = f2bf(uf(rng));

    std::vector<float> hSink(hl);
    for (int h = 0; h < hl; ++h) hSink[h] = -1.5f + 0.25f * static_cast<float>(h);

    std::vector<float> hCos(max_pos * (rd / 2)), hSin(max_pos * (rd / 2));
    for (int p = 0; p < max_pos; ++p) {
      for (int k = 0; k < rd / 2; ++k) {
        const double inv_freq = std::pow(10000.0, -2.0 * static_cast<double>(k) / rd);
        const double ang = static_cast<double>(p) * inv_freq;
        hCos[p * (rd / 2) + k] = static_cast<float>(std::cos(ang));
        hSin[p * (rd / 2) + k] = static_cast<float>(std::sin(ang));
      }
    }

    // Build synthetic split-half E2M1 comp_codes [n_comp, 256] + E4M3FN comp_scales [n_comp, 32]
    std::vector<uint8_t> hCompCodes(n_comp * 256), hCompScales(n_comp * 32);
    for (auto& b : hCompCodes) b = static_cast<uint8_t>(u8(rng));
    std::uniform_int_distribution<int> u_sc_e4(0x04, 0x44);  // subnormal + normal E4M3FN scales
    for (auto& s : hCompScales) {
      uint8_t v = static_cast<uint8_t>(u_sc_e4(rng));
      if ((v & 0x7Fu) == 0x7Fu) v = 0x38;
      s = v;
    }

    struct SaCase {
      const char* name;
      int64_t wlo;
      int64_t pos0;
      int wsrc_rows;
      int n_idx;
    };
    const SaCase scases[] = {
        {"win_only_start", 0, 0, 19, 0},
        {"win_only_mid", 73, 200, 146, 0},
        {"win_plus_fp4_comp", 73, 200, 146, 48},
        {"win_plus_fp4_multi_skip", 73, 200, 146, 112},
    };

    for (const auto& sc : scases) {
      std::vector<int64_t> hPos(rows);
      for (int r = 0; r < rows; ++r) hPos[r] = sc.pos0 + r;
      std::vector<__nv_bfloat16> hWsrc(sc.wsrc_rows * hd);
      for (auto& v : hWsrc) v = f2bf(uf(rng));
      std::vector<int64_t> hIdx(std::max(1, rows * sc.n_idx), -1);
      if (sc.n_idx > 0) {
        for (int r = 0; r < rows; ++r) {
          for (int ci = 0; ci < sc.n_idx; ++ci) {
            // Exercise all-(-1) block skip in middle (cb=1) AND tail (cb>=1 on row 3)!
            if (r == 3 && ci >= 32) {
              hIdx[r * sc.n_idx + ci] = -1;
            } else if (sc.n_idx >= 96 && (r % 2 == 0) && ci >= 32 && ci < 64) {
              hIdx[r * sc.n_idx + ci] = -1;
            } else if ((r + ci) % 9 == 0) {
              hIdx[r * sc.n_idx + ci] = -1;
            } else {
              hIdx[r * sc.n_idx + ci] = (r * 7 + ci * 3) % n_comp;
            }
          }
        }
      }

      // Exact CPU FP64/FP32 reference
      std::vector<float> ref(rows * hl * hd, 0.0f);
      for (int r = 0; r < rows; ++r) {
        const int64_t q_pos = hPos[r];
        const int64_t k_start = std::max(sc.wlo, q_pos - (win - 1));
        std::vector<std::vector<float>> keys;
        for (int64_t kp = k_start; kp <= q_pos; ++kp) {
          const int64_t sr = kp - sc.wlo;
          if (sr < 0 || sr >= sc.wsrc_rows) continue;
          std::vector<float> kv(hd);
          for (int d = 0; d < hd; ++d) kv[d] = bf2f(hWsrc[sr * hd + d]);
          keys.push_back(std::move(kv));
        }
        for (int ci = 0; ci < sc.n_idx; ++ci) {
          const int64_t cidx = hIdx[r * sc.n_idx + ci];
          if (cidx < 0) continue;
          std::vector<float> kv(hd);
          for (int d = 0; d < 256; ++d) {
            const uint8_t b = hCompCodes[cidx * 256 + d];
            const float slo = host_e4m3(hCompScales[cidx * 32 + (d >> 4)]);
            const float shi = host_e4m3(hCompScales[cidx * 32 + 16 + (d >> 4)]);
            kv[d] = host_e2m1(b & 15u) * slo;
            kv[256 + d] = host_e2m1((b >> 4) & 15u) * shi;
          }
          keys.push_back(std::move(kv));
        }
        for (int h = 0; h < hl; ++h) {
          std::vector<double> scores(keys.size());
          double m_max = static_cast<double>(hSink[h]);
          for (size_t ki = 0; ki < keys.size(); ++ki) {
            double dot = 0.0;
            for (int d = 0; d < hd; ++d)
              dot += static_cast<double>(bf2f(hQ[(r * h_stride + h) * hd + d])) * keys[ki][d];
            scores[ki] = dot * static_cast<double>(scale);
            if (scores[ki] > m_max) m_max = scores[ki];
          }
          double denom = std::exp(static_cast<double>(hSink[h]) - m_max);
          std::vector<double> acc(hd, 0.0);
          for (size_t ki = 0; ki < keys.size(); ++ki) {
            const double w = std::exp(scores[ki] - m_max);
            denom += w;
            for (int d = 0; d < hd; ++d) acc[d] += w * keys[ki][d];
          }
          const double inv_d = (denom > 0.0) ? (1.0 / denom) : 0.0;
          for (int d = 0; d < hd; ++d) ref[(r * hl + h) * hd + d] = static_cast<float>(acc[d] * inv_d);
          // Fused inverse RoPE on trailing rd=64 dims (448..511), interleaved (2*k, 2*k+1)
          for (int k = 0; k < rd / 2; ++k) {
            const float c = hCos[q_pos * (rd / 2) + k];
            const float s = -hSin[q_pos * (rd / 2) + k];
            const float a = ref[(r * hl + h) * hd + (hd - rd) + 2 * k];
            const float b = ref[(r * hl + h) * hd + (hd - rd) + 2 * k + 1];
            ref[(r * hl + h) * hd + (hd - rd) + 2 * k] = a * c - b * s;
            ref[(r * hl + h) * hd + (hd - rd) + 2 * k + 1] = b * c + a * s;
          }
        }
      }

      void *dQ = nullptr, *dWsrc = nullptr, *dWlo = nullptr, *dCC = nullptr, *dCS = nullptr;
      void *dIdx = nullptr, *dPos = nullptr, *dSink = nullptr, *dCos = nullptr, *dSin = nullptr;
      void* dOut = nullptr;
      cudaMalloc(&dQ, hQ.size() * 2);
      cudaMalloc(&dWsrc, hWsrc.size() * 2);
      cudaMalloc(&dWlo, sizeof(int64_t));
      cudaMalloc(&dCC, hCompCodes.size());
      cudaMalloc(&dCS, hCompScales.size());
      cudaMalloc(&dIdx, hIdx.size() * sizeof(int64_t));
      cudaMalloc(&dPos, hPos.size() * sizeof(int64_t));
      cudaMalloc(&dSink, hSink.size() * sizeof(float));
      cudaMalloc(&dCos, hCos.size() * sizeof(float));
      cudaMalloc(&dSin, hSin.size() * sizeof(float));
      cudaMalloc(&dOut, hQ.size() * 2);
      cudaMemcpy(dQ, hQ.data(), hQ.size() * 2, cudaMemcpyHostToDevice);
      cudaMemcpy(dWsrc, hWsrc.data(), hWsrc.size() * 2, cudaMemcpyHostToDevice);
      cudaMemcpy(dWlo, &sc.wlo, sizeof(int64_t), cudaMemcpyHostToDevice);
      cudaMemcpy(dCC, hCompCodes.data(), hCompCodes.size(), cudaMemcpyHostToDevice);
      cudaMemcpy(dCS, hCompScales.data(), hCompScales.size(), cudaMemcpyHostToDevice);
      cudaMemcpy(dIdx, hIdx.data(), hIdx.size() * sizeof(int64_t), cudaMemcpyHostToDevice);
      cudaMemcpy(dPos, hPos.data(), hPos.size() * sizeof(int64_t), cudaMemcpyHostToDevice);
      cudaMemcpy(dSink, hSink.data(), hSink.size() * sizeof(float), cudaMemcpyHostToDevice);
      cudaMemcpy(dCos, hCos.data(), hCos.size() * sizeof(float), cudaMemcpyHostToDevice);
      cudaMemcpy(dSin, hSin.data(), hSin.size() * sizeof(float), cudaMemcpyHostToDevice);
      cudaMemset(dOut, 0x55, hQ.size() * 2);

      const int rc = launch_dsv41_sparse_attn_prefill_sm120(
          reinterpret_cast<uint64_t>(dQ), reinterpret_cast<uint64_t>(dWsrc),
          reinterpret_cast<uint64_t>(dWlo), (sc.n_idx > 0) ? reinterpret_cast<uint64_t>(dCC) : 0,
          (sc.n_idx > 0) ? reinterpret_cast<uint64_t>(dCS) : 0,
          (sc.n_idx > 0) ? reinterpret_cast<uint64_t>(dIdx) : 0,
          reinterpret_cast<uint64_t>(dPos), reinterpret_cast<uint64_t>(dSink),
          reinterpret_cast<uint64_t>(dCos), reinterpret_cast<uint64_t>(dSin),
          reinterpret_cast<uint64_t>(dOut), scale, rows, h_stride, sc.wsrc_rows, sc.n_idx, nullptr);
      cudaDeviceSynchronize();

      std::vector<__nv_bfloat16> got_raw(hQ.size());
      cudaMemcpy(got_raw.data(), dOut, hQ.size() * 2, cudaMemcpyDeviceToHost);
      std::vector<float> got(rows * hl * hd);
      bool all_fin = true;
      for (int r = 0; r < rows; ++r)
        for (int h = 0; h < hl; ++h)
          for (int d = 0; d < hd; ++d) {
            const float v = bf2f(got_raw[(r * h_stride + h) * hd + d]);
            got[(r * hl + h) * hd + d] = v;
            if (!std::isfinite(v)) all_fin = false;
          }
      float ma = 0.0f;
      const double db = sqnr_db(ref, got, ma);
      const double cs = cosine_sim(ref, got);
      std::printf("[Cycle8 Native-SA %s] rc=%d SQNR=%.2f dB cos=%.6f max_abs=%.5f finite=%d\n",
                  sc.name, rc, db, cs, ma, all_fin ? 1 : 0);
      cudaFree(dQ); cudaFree(dWsrc); cudaFree(dWlo); cudaFree(dCC); cudaFree(dCS);
      cudaFree(dIdx); cudaFree(dPos); cudaFree(dSink); cudaFree(dCos); cudaFree(dSin);
      cudaFree(dOut);
      if (rc != 0 || !all_fin || cs < 0.99999 || db < 52.0) {
        std::fprintf(stderr, "FAIL: Cycle8 Native-SA (%s) rc=%d SQNR=%.2f cos=%.6f\n", sc.name, rc,
                     db, cs);
        return false;
      }
    }
  }
  return true;
}

bool run_wave1_batched_decode_tc_tests(bf::dsv41::Dsv41NativeKernels& nk, std::mt19937& rng) {
  using namespace bf::dsv41;
  int dev = 0, major = 0;
  if (cudaGetDevice(&dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      major < 12) {
    return true;
  }
  std::uniform_real_distribution<float> uf(-0.75f, 0.75f);
  std::uniform_int_distribution<int> u8(0, 255), us(123, 127), us_fp8(118, 122);
  std::string err;

  const int r_cases[] = {4, 5, 7, 8, 12, 16, 17, 24, 32, 48};
  constexpr int maxR = 48;

  // 1a. W4A16 TC Batched Dense GEMM (k_mxfp4_f16s_tc_gemm) vs scalar GEMV reference (F32 & BF16)
  {
    constexpr int N = 512, K = 1024;
    std::vector<uint8_t> hW(N * K), hS((N / 32) * (K / 32));
    for (auto& b : hW) {
      uint8_t x = static_cast<uint8_t>(u8(rng));
      if ((x & 0x7Fu) == 0x7Fu) x = 0x38;
      b = x;
    }
    for (auto& b : hS) b = static_cast<uint8_t>(us_fp8(rng));
    std::vector<__nv_bfloat16> hX(maxR * K);
    for (auto& v : hX) v = f2bf(uf(rng));

    std::vector<void*> allocs;
    auto up = [&](const void* src, size_t bytes) -> uint64_t {
      void* p = nullptr;
      cudaMalloc(&p, bytes);
      if (src) cudaMemcpy(p, src, bytes, cudaMemcpyHostToDevice);
      allocs.push_back(p);
      return reinterpret_cast<uint64_t>(p);
    };
    Dsv41Linear l{};
    l.words = up(hW.data(), hW.size());
    l.scales = up(hS.data(), hS.size());
    l.n = N;
    l.k = K;
    l.fmt = 1;
    l.fp4_words = up(nullptr, N * (K / 2));
    l.fp4_scales = up(nullptr, N * (K / 32) * sizeof(__half));
    if (!Dsv41NativeKernels::quantize_fp8_32x32_to_mxfp4_f16s(nullptr, l.words, l.scales,
                                                              l.fp4_words, l.fp4_scales, N, K,
                                                              err)) {
      std::fprintf(stderr, "FAIL: Wave1 linear quantize failed: %s\n", err.c_str());
      for (void* p : allocs) cudaFree(p);
      return false;
    }
    const uint64_t dX = up(hX.data(), hX.size() * 2);
    const uint64_t dY0 = up(nullptr, maxR * N * 4);
    const uint64_t dY1 = up(nullptr, maxR * N * 4);

    EnvGuard g_dtc("BLACKFOLD_DSV41_DEC_DENSE_TC");
    EnvGuard g_dmin("BLACKFOLD_DSV41_DEC_DENSE_TC_MIN_M");
    g_dmin.set("4");

    for (int M : r_cases) {
      for (int y_f32 : {1, 0}) {
        const Exl3DType dt = y_f32 ? Exl3DType::F32 : Exl3DType::BF16;
        g_dtc.set("0");
        if (!nk.linear(nullptr, l, dX, K, dY0, N, dt, M, 0, nullptr, err)) {
          std::fprintf(stderr, "FAIL: Wave1 linear scalar M=%d f32=%d: %s\n", M, y_f32,
                       err.c_str());
          for (void* p : allocs) cudaFree(p);
          return false;
        }
        g_dtc.set("1");
        if (!nk.linear(nullptr, l, dX, K, dY1, N, dt, M, 0, nullptr, err)) {
          std::fprintf(stderr, "FAIL: Wave1 linear TC M=%d f32=%d: %s\n", M, y_f32, err.c_str());
          for (void* p : allocs) cudaFree(p);
          return false;
        }
        cudaDeviceSynchronize();
        std::vector<float> ref(M * N), got(M * N);
        if (y_f32) {
          cudaMemcpy(ref.data(), reinterpret_cast<void*>(dY0), ref.size() * 4,
                     cudaMemcpyDeviceToHost);
          cudaMemcpy(got.data(), reinterpret_cast<void*>(dY1), got.size() * 4,
                     cudaMemcpyDeviceToHost);
        } else {
          std::vector<__nv_bfloat16> b0(M * N), b1(M * N);
          cudaMemcpy(b0.data(), reinterpret_cast<void*>(dY0), b0.size() * 2,
                     cudaMemcpyDeviceToHost);
          cudaMemcpy(b1.data(), reinterpret_cast<void*>(dY1), b1.size() * 2,
                     cudaMemcpyDeviceToHost);
          for (size_t i = 0; i < ref.size(); ++i) {
            ref[i] = bf2f(b0[i]);
            got[i] = bf2f(b1[i]);
          }
        }
        bool fin = true;
        for (float v : got)
          if (!std::isfinite(v)) fin = false;
        float ma = 0.0f;
        const double db = sqnr_db(ref, got, ma);
        const double cs = cosine_sim(ref, got);
        if (M == 4 || M == 16 || M == 48) {
          std::printf("[Wave1 W4A16-TC Linear M=%2d %s] SQNR=%.2f dB cos=%.6f max_abs=%.5f\n", M,
                      y_f32 ? "F32 " : "BF16", db, cs, ma);
        }
        if (!fin || cs < 0.9999 || db < 45.0) {
          std::fprintf(stderr, "FAIL: Wave1 W4A16-TC Linear M=%d f32=%d SQNR=%.2f cos=%.6f\n", M,
                       y_f32, db, cs);
          for (void* p : allocs) cudaFree(p);
          return false;
        }
      }
    }

    // Verify exact bypass under g_force_exact_moe=true
    {
      const uint64_t dWs = up(nullptr, N * K * 2);
      Dsv41NativeKernels::set_force_exact_moe(true);
      const bool ok_ex = nk.linear(nullptr, l, dX, K, dY0, N, Exl3DType::F32, 16, dWs, nullptr,
                                   err);
      Dsv41NativeKernels::set_force_exact_moe(false);
      if (!ok_ex) {
        std::fprintf(stderr, "FAIL: Wave1 linear exact bypass failed: %s\n", err.c_str());
        for (void* p : allocs) cudaFree(p);
        return false;
      }
    }
    for (void* p : allocs) cudaFree(p);
  }

  // 1b. W4A16 TC Shared Expert + BM=16 Batched TC Routed MoE + CUDA Graph Capture & Dual Replay
  {
    // Small E=8 forces hot experts with count=9..16 tokens at R=16..48, exercising both mi=0 and mi=1!
    constexpr int E = 8, H = 512, W = 192, top_k = 6, slots = top_k + 1;
    constexpr float limit = 10.0f;
    if (!nk.reserve(maxR, top_k, E, W, H, err)) {
      std::fprintf(stderr, "FAIL: Wave1 nk.reserve failed: %s\n", err.c_str());
      return false;
    }

    std::vector<uint8_t> hW1(E * W * (H / 2)), hS1(E * W * (H / 32));
    std::vector<uint8_t> hW3(E * W * (H / 2)), hS3(E * W * (H / 32));
    std::vector<uint8_t> hW2(E * H * (W / 2)), hS2(E * H * (W / 32));
    std::vector<uint8_t> hSh1(W * H), hShS1((W / 32) * (H / 32));
    std::vector<uint8_t> hSh3(W * H), hShS3((W / 32) * (H / 32));
    std::vector<uint8_t> hSh2(H * W), hShS2((H / 32) * (W / 32));
    for (auto* v : {&hW1, &hW3, &hW2})
      for (auto& b : *v) b = static_cast<uint8_t>(u8(rng));
    for (auto* v : {&hS1, &hS3, &hS2})
      for (auto& b : *v) b = static_cast<uint8_t>(us(rng));
    for (auto* v : {&hShS1, &hShS3, &hShS2})
      for (auto& b : *v) b = static_cast<uint8_t>(us_fp8(rng));
    for (auto* v : {&hSh1, &hSh3, &hSh2})
      for (auto& b : *v) {
        uint8_t x = static_cast<uint8_t>(u8(rng));
        if ((x & 0x7Fu) == 0x7Fu) x = 0x38;
        b = x;
      }

    std::vector<__nv_bfloat16> hX(maxR * H), hX2(maxR * H);
    for (auto& v : hX) v = f2bf(uf(rng));
    for (auto& v : hX2) v = f2bf(uf(rng));

    std::vector<int32_t> hPick(maxR * slots);
    std::vector<float> hWts(maxR * slots);
    for (int r = 0; r < maxR; ++r) {
      for (int s = 0; s < top_k; ++s) {
        // Exercise hot experts (0,1,2) + OEA pick=-1 pruning
        if ((r == 3 && s == 4) || (r == 17 && s == 5)) {
          hPick[r * slots + s] = -1;
          hWts[r * slots + s] = 0.0f;
        } else {
          hPick[r * slots + s] = (s < 3) ? (s % 3) : ((r + s) % E);
          hWts[r * slots + s] = 0.14f + 0.03f * static_cast<float>(s);
        }
      }
      hPick[r * slots + top_k] = E;
      hWts[r * slots + top_k] = 1.0f;
    }

    std::vector<void*> allocs;
    auto up = [&](const void* src, size_t bytes) -> uint64_t {
      void* p = nullptr;
      cudaMalloc(&p, bytes);
      if (src) cudaMemcpy(p, src, bytes, cudaMemcpyHostToDevice);
      allocs.push_back(p);
      return reinterpret_cast<uint64_t>(p);
    };

    Dsv41Experts ex{};
    ex.is_native = true;
    ex.count = E + 1;
    ex.dims = H;
    ex.width = W;
    ex.mxfp4_w1 = up(hW1.data(), hW1.size()); ex.mxfp4_s1 = up(hS1.data(), hS1.size());
    ex.mxfp4_w3 = up(hW3.data(), hW3.size()); ex.mxfp4_s3 = up(hS3.data(), hS3.size());
    ex.mxfp4_w2 = up(hW2.data(), hW2.size()); ex.mxfp4_s2 = up(hS2.data(), hS2.size());

    auto make_sh = [&](const std::vector<uint8_t>& w, const std::vector<uint8_t>& s, uint32_t n,
                       uint32_t k) -> Dsv41Linear {
      Dsv41Linear l{};
      l.words = up(w.data(), w.size());
      l.scales = up(s.data(), s.size());
      l.n = n;
      l.k = k;
      l.fmt = 1;
      l.fp4_words = up(nullptr, n * (k / 2));
      l.fp4_scales = up(nullptr, n * (k / 32) * sizeof(__half));
      if (!Dsv41NativeKernels::quantize_fp8_32x32_to_mxfp4_f16s(nullptr, l.words, l.scales,
                                                                l.fp4_words, l.fp4_scales, n, k,
                                                                err)) {
        std::fprintf(stderr, "FAIL: Wave1 shared quant failed: %s\n", err.c_str());
        std::exit(1);
      }
      return l;
    };
    ex.sh_w1 = make_sh(hSh1, hShS1, W, H);
    ex.sh_w3 = make_sh(hSh3, hShS3, W, H);
    ex.sh_w2 = make_sh(hSh2, hShS2, H, W);

    const uint64_t dX = up(hX.data(), hX.size() * 2);
    const uint64_t dPick = up(hPick.data(), hPick.size() * 4);
    const uint64_t dWts = up(hWts.data(), hWts.size() * 4);
    const uint64_t dOutRef = up(nullptr, maxR * H * 4);
    const uint64_t dOutTc = up(nullptr, maxR * H * 4);
    const uint64_t dScr = up(nullptr, maxR * slots * W * 2);

    EnvGuard g_dtc("BLACKFOLD_DSV41_DEC_DENSE_TC");
    EnvGuard g_dmin("BLACKFOLD_DSV41_DEC_DENSE_TC_MIN_M");
    EnvGuard g_tcm("BLACKFOLD_DSV41_TC_MOE_MIN_R");
    g_dmin.set("5");

    for (int R : r_cases) {
      // Reference: scalar shared + scalar decode routed (DEC_DENSE_TC=0, TC_MOE_MIN_R=64)
      g_dtc.set("0");
      g_tcm.set("64");
      if (!nk.experts(nullptr, ex, dX, H, dPick, dWts, dOutRef, dScr, R, slots, limit, err, 0,
                      false)) {
        std::fprintf(stderr, "FAIL: Wave1 experts scalar R=%d: %s\n", R, err.c_str());
        for (void* p : allocs) cudaFree(p);
        return false;
      }
      // Candidate: W4A16 TC shared (R>=5) + BM=16 Batched TC routed (R>=8)
      g_dtc.set("1");
      g_tcm.set("8");
      if (!nk.experts(nullptr, ex, dX, H, dPick, dWts, dOutTc, dScr, R, slots, limit, err, 0,
                      false)) {
        std::fprintf(stderr, "FAIL: Wave1 experts TC R=%d: %s\n", R, err.c_str());
        for (void* p : allocs) cudaFree(p);
        return false;
      }
      cudaDeviceSynchronize();
      std::vector<float> ref(R * H), got(R * H);
      cudaMemcpy(ref.data(), reinterpret_cast<void*>(dOutRef), ref.size() * 4,
                 cudaMemcpyDeviceToHost);
      cudaMemcpy(got.data(), reinterpret_cast<void*>(dOutTc), got.size() * 4,
                 cudaMemcpyDeviceToHost);
      bool fin = true;
      for (float v : got)
        if (!std::isfinite(v)) fin = false;
      float ma = 0.0f;
      const double db = sqnr_db(ref, got, ma);
      const double cs = cosine_sim(ref, got);
      if (R == 5 || R == 8 || R == 16 || R == 32 || R == 48) {
        std::printf("[Wave1 Batched-TC MoE+Shared R=%2d] SQNR=%.2f dB cos=%.6f max_abs=%.5f\n", R,
                    db, cs, ma);
      }
      if (!fin || cs < 0.9999 || db < 45.0) {
        std::fprintf(stderr, "FAIL: Wave1 Batched-TC MoE+Shared R=%d SQNR=%.2f cos=%.6f\n", R, db,
                     cs);
        for (void* p : allocs) cudaFree(p);
        return false;
      }
    }

    // CUDA Graph capture + dual replay bit-exactness for R=16 and R=48
    g_dtc.set("1");
    g_tcm.set("8");
    cudaStream_t cap_s = nullptr;
    cudaStreamCreateWithFlags(&cap_s, cudaStreamNonBlocking);
    const uint64_t dLinOut = up(nullptr, maxR * W * 2);
    const uint64_t dLinRef = up(nullptr, maxR * W * 2);
    for (int R : {16, 48}) {
      cudaGraph_t graph = nullptr;
      cudaGraphExec_t exec = nullptr;
      cudaStreamBeginCapture(cap_s, cudaStreamCaptureModeThreadLocal);
      const bool ok_lin = nk.linear(reinterpret_cast<Stream>(cap_s), ex.sh_w1, dX, H, dLinOut, W,
                                    Exl3DType::BF16, R, 0, nullptr, err);
      const bool ok_exp = nk.experts(reinterpret_cast<Stream>(cap_s), ex, dX, H, dPick, dWts,
                                     dOutTc, dScr, R, slots, limit, err, 0, false);
      cudaError_t cap_e = cudaStreamEndCapture(cap_s, &graph);
      if (!ok_lin || !ok_exp || cap_e != cudaSuccess || graph == nullptr) {
        std::fprintf(stderr, "FAIL: Wave1 CUDA graph capture R=%d failed (lin=%d exp=%d err=%s)\n",
                     R, ok_lin ? 1 : 0, ok_exp ? 1 : 0, err.c_str());
        if (graph) cudaGraphDestroy(graph);
        cudaStreamDestroy(cap_s);
        for (void* p : allocs) cudaFree(p);
        return false;
      }
      cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);

      // Replay 1 (with hX) vs eager
      cudaMemcpyAsync(reinterpret_cast<void*>(dX), hX.data(), R * H * 2, cudaMemcpyHostToDevice,
                      cap_s);
      cudaGraphLaunch(exec, cap_s);
      cudaStreamSynchronize(cap_s);
      std::vector<float> g1(R * H), e1(R * H);
      std::vector<uint16_t> lg1(R * W), le1(R * W);
      cudaMemcpy(g1.data(), reinterpret_cast<void*>(dOutTc), g1.size() * 4, cudaMemcpyDeviceToHost);
      cudaMemcpy(lg1.data(), reinterpret_cast<void*>(dLinOut), lg1.size() * 2,
                 cudaMemcpyDeviceToHost);
      nk.linear(nullptr, ex.sh_w1, dX, H, dLinRef, W, Exl3DType::BF16, R, 0, nullptr, err);
      nk.experts(nullptr, ex, dX, H, dPick, dWts, dOutRef, dScr, R, slots, limit, err, 0, false);
      cudaDeviceSynchronize();
      cudaMemcpy(e1.data(), reinterpret_cast<void*>(dOutRef), e1.size() * 4,
                 cudaMemcpyDeviceToHost);
      cudaMemcpy(le1.data(), reinterpret_cast<void*>(dLinRef), le1.size() * 2,
                 cudaMemcpyDeviceToHost);

      // Replay 2 (with hX2) vs eager
      cudaMemcpyAsync(reinterpret_cast<void*>(dX), hX2.data(), R * H * 2, cudaMemcpyHostToDevice,
                      cap_s);
      cudaGraphLaunch(exec, cap_s);
      cudaStreamSynchronize(cap_s);
      std::vector<float> g2(R * H), e2(R * H);
      std::vector<uint16_t> lg2(R * W), le2(R * W);
      cudaMemcpy(g2.data(), reinterpret_cast<void*>(dOutTc), g2.size() * 4, cudaMemcpyDeviceToHost);
      cudaMemcpy(lg2.data(), reinterpret_cast<void*>(dLinOut), lg2.size() * 2,
                 cudaMemcpyDeviceToHost);
      nk.linear(nullptr, ex.sh_w1, dX, H, dLinRef, W, Exl3DType::BF16, R, 0, nullptr, err);
      nk.experts(nullptr, ex, dX, H, dPick, dWts, dOutRef, dScr, R, slots, limit, err, 0, false);
      cudaDeviceSynchronize();
      cudaMemcpy(e2.data(), reinterpret_cast<void*>(dOutRef), e2.size() * 4,
                 cudaMemcpyDeviceToHost);
      cudaMemcpy(le2.data(), reinterpret_cast<void*>(dLinRef), le2.size() * 2,
                 cudaMemcpyDeviceToHost);

      float ma1 = 0.0f, ma2 = 0.0f;
      const double db1 = sqnr_db(e1, g1, ma1);
      const double db2 = sqnr_db(e2, g2, ma2);
      const bool lin_eq = (lg1 == le1) && (lg2 == le2);
      std::printf("[Wave1 CUDA Graph Dual-Replay R=%2d] lin_bit_exact=%d | replay1=%.2f dB "
                  "(max=%.2e) | replay2=%.2f dB (max=%.2e)\n",
                  R, lin_eq ? 1 : 0, db1, ma1, db2, ma2);
      cudaGraphExecDestroy(exec);
      cudaGraphDestroy(graph);
      if (!lin_eq || db1 < 100.0 || db2 < 100.0) {
        std::fprintf(stderr,
                     "FAIL: Wave1 CUDA graph replay mismatch R=%d (lin=%d db1=%.2f db2=%.2f)\n", R,
                     lin_eq ? 1 : 0, db1, db2);
        cudaStreamDestroy(cap_s);
        for (void* p : allocs) cudaFree(p);
        return false;
      }
    }
    cudaStreamDestroy(cap_s);
    for (void* p : allocs) cudaFree(p);
  }
  return true;
}
bool run_wave2a_prefill_moe_and_h32_tests(bf::dsv41::Dsv41NativeKernels& nk, std::mt19937& rng) {
  using namespace bf::dsv41;
  int dev = 0, major = 0;
  if (cudaGetDevice(&dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      major < 12) {
    return true;
  }
  std::uniform_real_distribution<float> uf(-0.75f, 0.75f);
  std::uniform_int_distribution<int> u8(0, 255), us(123, 127), us_fp8(118, 122);
  std::string err;

  // 2A.1 Vectorized 4-thread-per-block H32 quant + Dual (raw+H32) quant bit-exact / >=50 dB parity
  //      Tests BOTH K=576 (non-multiple of 256 -> partial warp tail!) and K=2048.
  for (int K : {576, 2048}) {
    constexpr int R = 37;
    const size_t nblk = static_cast<size_t>(K / 32);
    const size_t ldx_unaligned = static_cast<size_t>(K + 1);  // forces scalar fwht32_warp path!
    std::vector<__nv_bfloat16> hX(R * K), hXu(R * ldx_unaligned, f2bf(0.0f));
    for (int r = 0; r < R; ++r) {
      for (int c = 0; c < K; ++c) {
        const __nv_bfloat16 v = f2bf(uf(rng));
        hX[r * K + c] = v;
        hXu[r * ldx_unaligned + c] = v;
      }
    }

    std::vector<void*> allocs;
    auto up = [&](const void* src, size_t bytes) -> uint64_t {
      void* p = nullptr;
      cudaMalloc(&p, bytes);
      if (src) cudaMemcpy(p, src, bytes, cudaMemcpyHostToDevice);
      allocs.push_back(p);
      return reinterpret_cast<uint64_t>(p);
    };
    const uint64_t dX = up(hX.data(), hX.size() * 2);
    const uint64_t dXu = up(hXu.data(), hXu.size() * 2);
    const uint64_t dH32RefQ = up(nullptr, R * (K / 2));
    const uint64_t dH32RefS = up(nullptr, R * nblk);
    const uint64_t dH32VecQ = up(nullptr, R * (K / 2));
    const uint64_t dH32VecS = up(nullptr, R * nblk);
    const uint64_t dDualRawQ = up(nullptr, R * (K / 2));
    const uint64_t dDualRawS = up(nullptr, R * nblk);
    const uint64_t dDualH32Q = up(nullptr, R * (K / 2));
    const uint64_t dDualH32S = up(nullptr, R * nblk);
    const uint64_t dRefRawQ = up(nullptr, R * (K / 2));
    const uint64_t dRefRawS = up(nullptr, R * nblk);
    const uint64_t dRefDualH32Q = up(nullptr, R * (K / 2));
    const uint64_t dRefDualH32S = up(nullptr, R * nblk);

    if (!Dsv41NativeKernels::quantize_bf16_to_mxfp4_h32(nullptr, dXu, ldx_unaligned, dH32RefQ,
                                                        dH32RefS, R, K, err) ||
        !Dsv41NativeKernels::quantize_bf16_to_mxfp4_h32(nullptr, dX, K, dH32VecQ, dH32VecS, R, K,
                                                        err) ||
        !Dsv41NativeKernels::quantize_bf16_to_mxfp4_dual(nullptr, dX, K, dDualRawQ, dDualRawS,
                                                         dDualH32Q, dDualH32S, R, K, err) ||
        !Dsv41NativeKernels::quantize_bf16_to_mxfp4_dual(nullptr, dXu, ldx_unaligned, dRefRawQ,
                                                         dRefRawS, dRefDualH32Q, dRefDualH32S, R, K,
                                                         err)) {
      std::fprintf(stderr, "FAIL: Wave2A quant K=%d failed: %s\n", K, err.c_str());
      for (void* p : allocs) cudaFree(p);
      return false;
    }
    cudaDeviceSynchronize();

    auto dl_dequant = [&](uint64_t dq, uint64_t ds, std::vector<uint8_t>& q,
                          std::vector<uint8_t>& s) -> std::vector<float> {
      q.resize(R * (K / 2));
      s.resize(R * nblk);
      cudaMemcpy(q.data(), reinterpret_cast<void*>(dq), q.size(), cudaMemcpyDeviceToHost);
      cudaMemcpy(s.data(), reinterpret_cast<void*>(ds), s.size(), cudaMemcpyDeviceToHost);
      std::vector<float> f(R * K);
      for (int r = 0; r < R; ++r) {
        for (int b = 0; b < static_cast<int>(nblk); ++b) {
          const float sc = host_ue8m0(s[r * nblk + b]);
          for (int i = 0; i < 16; ++i) {
            const uint8_t pk = q[r * (K / 2) + b * 16 + i];
            f[r * K + b * 32 + 2 * i] = host_e2m1(pk & 15u) * sc;
            f[r * K + b * 32 + 2 * i + 1] = host_e2m1((pk >> 4) & 15u) * sc;
          }
        }
      }
      return f;
    };

    std::vector<uint8_t> q0, s0, q1, s1, q2, s2, qr0, sr0, qr1, sr1;
    auto fH32Ref = dl_dequant(dH32RefQ, dH32RefS, q0, s0);
    auto fH32Vec = dl_dequant(dH32VecQ, dH32VecS, q1, s1);
    auto fDualH32 = dl_dequant(dDualH32Q, dDualH32S, q2, s2);
    auto fRefRaw = dl_dequant(dRefRawQ, dRefRawS, qr0, sr0);
    auto fDualRaw = dl_dequant(dDualRawQ, dDualRawS, qr1, sr1);

    float ma_h = 0.0f, ma_r = 0.0f;
    const double db_h32 = sqnr_db(fH32Ref, fH32Vec, ma_h);
    const double db_raw = sqnr_db(fRefRaw, fDualRaw, ma_r);
    const bool dual_h32_eq = (q1 == q2 && s1 == s2);
    const bool h32_bit_eq = (q0 == q1 && s0 == s1);
    const bool raw_bit_eq = (qr0 == qr1 && sr0 == sr1);
    std::printf("[Wave2A Vec4+Dual Quant K=%4d] h32_vs_warp=%.2f dB (bit_eq=%d) | "
                "dual_h32_eq=%d | raw_vs_ref=%.2f dB (bit_eq=%d)\n",
                K, db_h32, h32_bit_eq ? 1 : 0, dual_h32_eq ? 1 : 0, db_raw, raw_bit_eq ? 1 : 0);
    for (void* p : allocs) cudaFree(p);
    if (!dual_h32_eq || db_h32 < 50.0 || db_raw < 50.0) {
      std::fprintf(stderr, "FAIL: Wave2A Vec4+Dual Quant K=%d mismatch\n", K);
      return false;
    }
  }

  // 2A.2 Fused Shared W13+SwiGLU+H32 + Expert-Persistent MOE_L2_MGROUP={128,256,512,1024}
  //      x W2_COL_GROUP={1,2,4} on R=4096, E=16 (experts have ~1536 tokens -> multi-m_sub + tail!)
  {
    constexpr int R = 4096, E = 16, H = 512, W = 192, top_k = 6, slots = top_k + 1;
    constexpr float limit = 10.0f;
    std::vector<uint8_t> hW1(E * W * (H / 2)), hS1(E * W * (H / 32));
    std::vector<uint8_t> hW3(E * W * (H / 2)), hS3(E * W * (H / 32));
    std::vector<uint8_t> hW2(E * H * (W / 2)), hS2(E * H * (W / 32));
    std::vector<uint8_t> hSh1(W * H), hShS1((W / 32) * (H / 32));
    std::vector<uint8_t> hSh3(W * H), hShS3((W / 32) * (H / 32));
    std::vector<uint8_t> hSh2(H * W), hShS2((H / 32) * (W / 32));
    for (auto* v : {&hW1, &hW3, &hW2})
      for (auto& b : *v) b = static_cast<uint8_t>(u8(rng));
    for (auto* v : {&hS1, &hS3, &hS2})
      for (auto& b : *v) b = static_cast<uint8_t>(us(rng));
    for (auto* v : {&hShS1, &hShS3, &hShS2})
      for (auto& b : *v) b = static_cast<uint8_t>(us_fp8(rng));
    for (auto* v : {&hSh1, &hSh3, &hSh2})
      for (auto& b : *v) {
        uint8_t x = static_cast<uint8_t>(u8(rng));
        if ((x & 0x7Fu) == 0x7Fu) x = 0x38;
        b = x;
      }

    std::vector<__nv_bfloat16> hX(R * H);
    for (auto& v : hX) v = f2bf(uf(rng));
    std::vector<int32_t> hPick(R * slots);
    std::vector<float> hWts(R * slots);
    for (int r = 0; r < R; ++r) {
      for (int s = 0; s < top_k; ++s) {
        // Non-uniform expert counts (some > 1600, some partial tails % 128 != 0)
        hPick[r * slots + s] = (s == 0 && (r % 5 != 0)) ? 0 : ((r * 3 + s * 5) % E);
        hWts[r * slots + s] = 0.14f + 0.03f * static_cast<float>(s);
      }
      hPick[r * slots + top_k] = E;
      hWts[r * slots + top_k] = 1.0f;
    }

    std::vector<void*> allocs;
    auto up = [&](const void* src, size_t bytes) -> uint64_t {
      void* p = nullptr;
      cudaMalloc(&p, bytes);
      if (src) cudaMemcpy(p, src, bytes, cudaMemcpyHostToDevice);
      allocs.push_back(p);
      return reinterpret_cast<uint64_t>(p);
    };

    Dsv41Experts ex{};
    ex.is_native = true;
    ex.count = E + 1;
    ex.dims = H;
    ex.width = W;
    ex.mxfp4_w1 = up(hW1.data(), hW1.size()); ex.mxfp4_s1 = up(hS1.data(), hS1.size());
    ex.mxfp4_w3 = up(hW3.data(), hW3.size()); ex.mxfp4_s3 = up(hS3.data(), hS3.size());
    ex.mxfp4_w2 = up(hW2.data(), hW2.size()); ex.mxfp4_s2 = up(hS2.data(), hS2.size());

    auto mk_sh = [&](const std::vector<uint8_t>& w, const std::vector<uint8_t>& s, uint32_t n,
                     uint32_t k) -> Dsv41Linear {
      Dsv41Linear l{};
      l.words = up(w.data(), w.size());
      l.scales = up(s.data(), s.size());
      l.n = n;
      l.k = k;
      l.fmt = 1;
      l.pf4_words = up(nullptr, n * (k / 2));
      l.pf4_scales = up(nullptr, n * (k / 32));
      if (!Dsv41NativeKernels::quantize_fp8_32x32_to_mxfp4_h32_ue8m0(nullptr, l.words, l.scales,
                                                                     l.pf4_words, l.pf4_scales, n,
                                                                     k, err)) {
        std::fprintf(stderr, "FAIL: Wave2A shared H32 quant failed: %s\n", err.c_str());
        std::exit(1);
      }
      return l;
    };
    ex.sh_w1 = mk_sh(hSh1, hShS1, W, H);
    ex.sh_w3 = mk_sh(hSh3, hShS3, W, H);
    ex.sh_w2 = mk_sh(hSh2, hShS2, H, W);

    const uint64_t dX = up(hX.data(), hX.size() * 2);
    const uint64_t dPick = up(hPick.data(), hPick.size() * 4);
    const uint64_t dWts = up(hWts.data(), hWts.size() * 4);
    const uint64_t dOutRef = up(nullptr, R * H * 2);
    const uint64_t dOutCand = up(nullptr, R * H * 2);
    const uint64_t dOutExact = up(nullptr, R * H * 4);
    const uint64_t dScr = up(nullptr, R * slots * W * 2);
    const uint64_t dWs = up(nullptr, W * H * 2);

    EnvGuard g_w4a4("BLACKFOLD_DSV41_PREFILL_W4A4");
    EnvGuard g_pf4("BLACKFOLD_DSV41_PREFILL_DENSE_FP4");
    EnvGuard g_dir("BLACKFOLD_DSV41_W2_DIRECT_BF16");
    EnvGuard g_cg("BLACKFOLD_DSV41_W2_COL_GROUP");
    EnvGuard g_mg("BLACKFOLD_DSV41_MOE_L2_MGROUP");
    EnvGuard g_fsh("BLACKFOLD_DSV41_FUSED_SHARED_PF");
    g_w4a4.set("1");
    g_pf4.set("1");
    g_dir.set("1");

    // Baseline unfused (MGROUP=128, CG=1, FUSED_SHARED_PF=0) + Exact FP32 ref
    g_mg.set("128");
    g_cg.set("1");
    g_fsh.set("0");
    if (!nk.experts(nullptr, ex, dX, H, dPick, dWts, dOutRef, dScr, R, slots, limit, err, dWs,
                    true)) {
      std::fprintf(stderr, "FAIL: Wave2A ref (mg=128 fsh=0) failed: %s\n", err.c_str());
      for (void* p : allocs) cudaFree(p);
      return false;
    }
    Dsv41NativeKernels::set_force_exact_moe(true);
    if (!nk.experts(nullptr, ex, dX, H, dPick, dWts, dOutExact, dScr, R, slots, limit, err, dWs,
                    false)) {
      Dsv41NativeKernels::set_force_exact_moe(false);
      std::fprintf(stderr, "FAIL: Wave2A exact failed: %s\n", err.c_str());
      for (void* p : allocs) cudaFree(p);
      return false;
    }
    Dsv41NativeKernels::set_force_exact_moe(false);
    cudaDeviceSynchronize();

    auto dl_bf16 = [&](uint64_t p) {
      std::vector<__nv_bfloat16> b(R * H);
      cudaMemcpy(b.data(), reinterpret_cast<void*>(p), b.size() * 2, cudaMemcpyDeviceToHost);
      std::vector<float> f(R * H);
      for (size_t i = 0; i < f.size(); ++i) f[i] = bf2f(b[i]);
      return f;
    };
    auto fRefUnfused = dl_bf16(dOutRef);
    std::vector<float> fExact(R * H);
    cudaMemcpy(fExact.data(), reinterpret_cast<void*>(dOutExact), fExact.size() * 4,
               cudaMemcpyDeviceToHost);

    // Check FUSED_SHARED_PF=1 vs FUSED_SHARED_PF=0 at MGROUP=128 (pure fused shared parity!)
    // Also check out_bf16=false (FP32 output with fused shared) vs out_bf16=true (>44 dB, cos>=0.9999)
    // and compare BOTH fused & unfused against exact FP32 ref (fExact).
    g_fsh.set("1");
    g_mg.set("128");
    g_cg.set("1");
    const uint64_t dOutFusedF32 = up(nullptr, R * H * 4);
    if (!nk.experts(nullptr, ex, dX, H, dPick, dWts, dOutCand, dScr, R, slots, limit, err, dWs,
                    true) ||
        !nk.experts(nullptr, ex, dX, H, dPick, dWts, dOutFusedF32, dScr, R, slots, limit, err, dWs,
                    false)) {
      std::fprintf(stderr, "FAIL: Wave2A fused shared failed: %s\n", err.c_str());
      for (void* p : allocs) cudaFree(p);
      return false;
    }
    cudaDeviceSynchronize();
    auto fFusedBase = dl_bf16(dOutCand);
    std::vector<float> fFusedF32(R * H);
    cudaMemcpy(fFusedF32.data(), reinterpret_cast<void*>(dOutFusedF32), fFusedF32.size() * 4,
               cudaMemcpyDeviceToHost);

    float ma_f = 0.0f, ma_fe = 0.0f, ma_ue = 0.0f, ma_bf = 0.0f;
    const double db_fsh = sqnr_db(fRefUnfused, fFusedBase, ma_f);
    const double cs_fsh = cosine_sim(fRefUnfused, fFusedBase);
    const double db_fsh_ex = sqnr_db(fExact, fFusedBase, ma_fe);
    const double cs_fsh_ex = cosine_sim(fExact, fFusedBase);
    const double db_unf_ex = sqnr_db(fExact, fRefUnfused, ma_ue);
    const double cs_unf_ex = cosine_sim(fExact, fRefUnfused);
    const double db_f32_bf16 = sqnr_db(fFusedF32, fFusedBase, ma_bf);
    const double cs_f32_bf16 = cosine_sim(fFusedF32, fFusedBase);
    std::printf("[Wave2A Fused Shared W13+SwiGLU+H32 R=%d] vs_unfused=%.2f dB (cos=%.6f) | "
                "vs_fused_f32=%.2f dB (cos=%.6f) | vs_exact=%.2f dB (cos=%.5f) vs unfused_exact=%.2f dB (cos=%.5f)\n",
                R, db_fsh, cs_fsh, db_f32_bf16, cs_f32_bf16, db_fsh_ex, cs_fsh_ex, db_unf_ex,
                cs_unf_ex);
    // Fused keeps exact FP32 SwiGLU into FWHT32+MXFP4 (higher precision than BF16-rounded unfused):
    // require >=32 dB & cos>=0.9995 vs unfused, >=44 dB & cos>=0.9999 vs FP32 fused path, and
    // accuracy vs exact FP32 ref at least as good as unfused (within 0.15 dB).
    if (db_fsh < 32.0 || cs_fsh < 0.9995 || db_f32_bf16 < 44.0 || cs_f32_bf16 < 0.9999 ||
        db_fsh_ex < db_unf_ex - 0.15 || cs_fsh_ex < cs_unf_ex - 5e-4 || cs_fsh_ex < 0.94) {
      std::fprintf(stderr,
                   "FAIL: Wave2A Fused Shared parity failed (db=%.2f cos=%.6f f32_db=%.2f "
                   "ex_db=%.2f vs %.2f)\n",
                   db_fsh, cs_fsh, db_f32_bf16, db_fsh_ex, db_unf_ex);
      for (void* p : allocs) cudaFree(p);
      return false;
    }

    // Check MOE_L2_MGROUP={128,256,512,1024} x W2_COL_GROUP={1,2,4} vs MGROUP=128 (fFusedBase)
    for (const char* mg_s : {"128", "256", "512", "1024"}) {
      for (const char* cg_s : {"1", "2", "4"}) {
        g_mg.set(mg_s);
        g_cg.set(cg_s);
        cudaMemset(reinterpret_cast<void*>(dOutCand), 0x33, R * H * 2);
        if (!nk.experts(nullptr, ex, dX, H, dPick, dWts, dOutCand, dScr, R, slots, limit, err, dWs,
                        true)) {
          std::fprintf(stderr, "FAIL: Wave2A mg=%s cg=%s failed: %s\n", mg_s, cg_s, err.c_str());
          for (void* p : allocs) cudaFree(p);
          return false;
        }
        cudaDeviceSynchronize();
        auto fGot = dl_bf16(dOutCand);
        bool fin = true;
        for (float v : fGot)
          if (!std::isfinite(v)) fin = false;
        float ma = 0.0f;
        const double db = sqnr_db(fFusedBase, fGot, ma);
        const double cs = cosine_sim(fFusedBase, fGot);
        const double cs_ex = cosine_sim(fExact, fGot);
        if (std::strcmp(cg_s, "2") == 0) {
          std::printf("[Wave2A L2-MGroup R=%d E=%d mg=%4s cg=%s] vs_mg128=%.2f dB (cos=%.6f) | "
                      "vs_exact_cos=%.5f finite=%d\n",
                      R, E, mg_s, cg_s, db, cs, cs_ex, fin ? 1 : 0);
        }
        // BF16 red.global.add.noftz.bf16x2 across 7 non-associative additions has a ~48.1 dB
        // 1-ULP accumulation floor across CTA completion orders; enforce >=45 dB & cos>=0.99995.
        if (!fin || db < 45.0 || cs < 0.99995 || cs_ex < cs_unf_ex - 5e-4 || cs_ex < 0.94) {
          std::fprintf(stderr, "FAIL: Wave2A L2-MGroup mg=%s cg=%s db=%.2f cos=%.6f\n", mg_s, cg_s,
                       db, cs);
          for (void* p : allocs) cudaFree(p);
          return false;
        }
      }
    }
    for (void* p : allocs) cudaFree(p);
  }
  return true;
}

bool run_wave2b_hc_quant_and_sa_mq4_tests(bf::dsv41::Dsv41NativeKernels& nk, std::mt19937& rng) {
  using namespace bf::dsv41;
  int dev = 0, major = 0;
  if (cudaGetDevice(&dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      major < 12) {
    return true;
  }
  std::uniform_real_distribution<float> uf(-0.75f, 0.75f);
  std::string err;

  // 2B.1 Fused HC-Pre -> H32 & Raw MXFP4 Quant: 100% BIT-EXACT parity vs standalone
  //      launch_hc_fused_pre_tc + Dsv41NativeKernels::quantize_bf16_to_mxfp4_dual
  //      across rows={256, 1024}, D=5120, HasPosted={true(BF16), true(F32), false}.
  {
    constexpr size_t D = 5120, HC = 4, wide = HC * D;
    constexpr size_t nblk = D >> 5;
    struct HcQCase {
      size_t rows;
      bool has_posted;
      bool posted_bf16;
      const char* name;
    };
    const HcQCase cases[] = {
        {256, true, true, "R256_postBF16"},
        {256, true, false, "R256_postF32"},
        {256, false, false, "R256_noPost"},
        {1024, true, true, "R1024_postBF16"},
    };
    for (const auto& tc : cases) {
      const size_t R = tc.rows;
      std::vector<void*> allocs;
      auto up = [&](const void* src, size_t bytes) -> uint64_t {
        void* p = nullptr;
        cudaMalloc(&p, bytes);
        if (src) cudaMemcpy(p, src, bytes, cudaMemcpyHostToDevice);
        allocs.push_back(p);
        return reinterpret_cast<uint64_t>(p);
      };

      std::vector<__nv_bfloat16> hH(R * wide), hWhc(24 * wide), hNw(D), hPostBf(R * D);
      std::vector<float> hPostF32(R * D), hPreIn(R * 4), hPostIn(R * 4), hCombIn(R * 16);
      std::vector<float> hBase(24), hScale(3);
      for (auto& v : hH) v = f2bf(uf(rng));
      for (auto& v : hWhc) v = f2bf(uf(rng) * 0.25f);
      for (auto& v : hNw) v = f2bf(0.5f + 0.5f * uf(rng));
      for (size_t i = 0; i < R * D; ++i) {
        const __nv_bfloat16 b = f2bf(uf(rng));
        hPostBf[i] = b;
        hPostF32[i] = bf2f(b);
      }
      for (auto& v : hPreIn) v = 0.25f + 0.25f * std::fabs(uf(rng));
      for (auto& v : hPostIn) v = 0.5f + 0.25f * std::fabs(uf(rng));
      for (auto& v : hCombIn) v = 0.1f + 0.15f * std::fabs(uf(rng));
      for (auto& v : hBase) v = uf(rng) * 0.2f;
      for (auto& v : hScale) v = 0.05f + 0.05f * std::fabs(uf(rng));

      const uint64_t dHIn = up(hH.data(), hH.size() * 2);
      const uint64_t dHOutRef = up(nullptr, hH.size() * 2);
      const uint64_t dHOutFus = up(nullptr, hH.size() * 2);
      const uint64_t dPosted = tc.posted_bf16 ? up(hPostBf.data(), hPostBf.size() * 2)
                                              : up(hPostF32.data(), hPostF32.size() * 4);
      const uint64_t dWhc = up(hWhc.data(), hWhc.size() * 2);
      const uint64_t dNw = up(hNw.data(), hNw.size() * 2);
      const uint64_t dPreIn = up(hPreIn.data(), hPreIn.size() * 4);
      const uint64_t dPostIn = up(hPostIn.data(), hPostIn.size() * 4);
      const uint64_t dCombIn = up(hCombIn.data(), hCombIn.size() * 4);
      const uint64_t dBase = up(hBase.data(), hBase.size() * 4);
      const uint64_t dScale = up(hScale.data(), hScale.size() * 4);
      const uint64_t dXRef = up(nullptr, R * D * 2);
      const uint64_t dXFus = up(nullptr, R * D * 2);
      const uint64_t dPreOut = up(nullptr, R * 4 * 4);
      const uint64_t dPostOut = up(nullptr, R * 4 * 4);
      const uint64_t dCombOut = up(nullptr, R * 16 * 4);
      const uint64_t dWs = up(nullptr, R * 32 * 4);

      const uint64_t dRefRawQ = up(nullptr, R * (D >> 1));
      const uint64_t dRefRawS = up(nullptr, R * nblk);
      const uint64_t dRefH32Q = up(nullptr, R * (D >> 1));
      const uint64_t dRefH32S = up(nullptr, R * nblk);
      const uint64_t dFusRawQ = up(nullptr, R * (D >> 1));
      const uint64_t dFusRawS = up(nullptr, R * nblk);
      const uint64_t dFusH32Q = up(nullptr, R * (D >> 1));
      const uint64_t dFusH32S = up(nullptr, R * nblk);

      if (!hc_fused_pre_tc_supports_quant(R, D, dHIn, dHOutFus, tc.has_posted, dPosted, dWhc, dNw,
                                          dXFus)) {
        std::fprintf(stderr, "FAIL: hc_fused_pre_tc_supports_quant(%s) expected true\n", tc.name);
        for (void* p : allocs) cudaFree(p);
        return false;
      }
      const int rc0 = launch_hc_fused_pre_tc(
          dHIn, dHOutRef, tc.has_posted, dPosted, dWhc, dScale, dBase, dPreIn, dPostIn, dCombIn,
          dNw, dXRef, dPreOut, dPostOut, dCombOut, dWs, R, D, 4, 1e-6f, 1e-6f, nullptr,
          tc.posted_bf16);
      const bool ok_q = Dsv41NativeKernels::quantize_bf16_to_mxfp4_dual(
          nullptr, dXRef, D, dRefRawQ, dRefRawS, dRefH32Q, dRefH32S, R, D, err);
      const int rc1 = launch_hc_fused_pre_tc(
          dHIn, dHOutFus, tc.has_posted, dPosted, dWhc, dScale, dBase, dPreIn, dPostIn, dCombIn,
          dNw, dXFus, dPreOut, dPostOut, dCombOut, dWs, R, D, 4, 1e-6f, 1e-6f, nullptr,
          tc.posted_bf16, reinterpret_cast<uint32_t*>(dFusH32Q),
          reinterpret_cast<uint8_t*>(dFusH32S), reinterpret_cast<uint32_t*>(dFusRawQ),
          reinterpret_cast<uint8_t*>(dFusRawS));
      cudaDeviceSynchronize();

      auto dl8 = [&](uint64_t p, size_t n) {
        std::vector<uint8_t> v(n);
        cudaMemcpy(v.data(), reinterpret_cast<void*>(p), n, cudaMemcpyDeviceToHost);
        return v;
      };
      const bool x_eq = (dl8(dXRef, R * D * 2) == dl8(dXFus, R * D * 2));
      const bool h32q_eq = (dl8(dRefH32Q, R * (D >> 1)) == dl8(dFusH32Q, R * (D >> 1)));
      const bool h32s_eq = (dl8(dRefH32S, R * nblk) == dl8(dFusH32S, R * nblk));
      const bool rawq_eq = (dl8(dRefRawQ, R * (D >> 1)) == dl8(dFusRawQ, R * (D >> 1)));
      const bool raws_eq = (dl8(dRefRawS, R * nblk) == dl8(dFusRawS, R * nblk));
      std::printf("[Wave2B HC-Pre Fused Quant %-14s] rc=(%d,%d) x_eq=%d h32=(%d,%d) raw=(%d,%d)\n",
                  tc.name, rc0, rc1, x_eq ? 1 : 0, h32q_eq ? 1 : 0, h32s_eq ? 1 : 0,
                  rawq_eq ? 1 : 0, raws_eq ? 1 : 0);
      for (void* p : allocs) cudaFree(p);
      if (rc0 != 0 || rc1 != 0 || !ok_q || !x_eq || !h32q_eq || !h32s_eq || !rawq_eq || !raws_eq) {
        std::fprintf(stderr, "FAIL: Wave2B HC-Pre Fused Quant mismatch on %s\n", tc.name);
        return false;
      }
    }

    // Verify prepare_fused_hc_quant / mark_fused_hc_quant cache wiring + exact-mode bypass
    uint32_t *qh = nullptr, *qr = nullptr;
    uint8_t *sh = nullptr, *sr = nullptr;
    Dsv41NativeKernels::set_force_exact_moe(true);
    const bool exact_blocked =
        !nk.prepare_fused_hc_quant(nullptr, 256, 5120, true, true, &qh, &sh, &qr, &sr);
    Dsv41NativeKernels::set_force_exact_moe(false);
    const bool ok_h32_prep =
        nk.prepare_fused_hc_quant(nullptr, 256, 5120, true, false, &qh, &sh, &qr, &sr) &&
        (qh != nullptr && sh != nullptr && qr == nullptr && sr == nullptr);
    const bool ok_dual_prep =
        nk.prepare_fused_hc_quant(nullptr, 256, 5120, true, true, &qh, &sh, &qr, &sr) &&
        (qh != nullptr && sh != nullptr && qr != nullptr && sr != nullptr && qh != qr);
    nk.invalidate_quant_cache();
    std::printf("[Wave2B HC-Pre Workspace Guards] exact_blocked=%d h32_prep=%d dual_prep=%d\n",
                exact_blocked ? 1 : 0, ok_h32_prep ? 1 : 0, ok_dual_prep ? 1 : 0);
    if (!exact_blocked || !ok_h32_prep || !ok_dual_prep) {
      std::fprintf(stderr, "FAIL: Wave2B HC-Pre workspace guard check failed\n");
      return false;
    }
  }

  // 2B.2 Multi-Query M_q=4, BN=16 Sliding-Window Sparse Attention Prefill (n_idx == 0)
  //      Test rows={1, 3, 4, 7, 16, 131, 512}, causal boundary (q_pos<128), non-contiguous POS
  //      (gap > 192), SINK==nullptr, h_stride=32, and exact interleaved inverse RoPE!
  {
    constexpr int HL = 16, HD = 512, RD = 64, WIN = 128;
    const float scale = 1.0f / std::sqrt(static_cast<float>(HD));
    struct SaMq4Case {
      int rows;
      int h_stride;
      int64_t wlo;
      int64_t pos0;
      bool has_sink;
      bool non_contig;
      bool cpu_ref;
      const char* name;
    };
    const SaMq4Case cases[] = {
        {1, 16, 0, 5, true, false, true, "R1_start"},
        {3, 16, 0, 10, true, false, true, "R3_tail"},
        {4, 32, 0, 60, true, false, true, "R4_stride32"},
        {7, 16, 0, 125, true, false, true, "R7_causal_cross128"},
        {16, 32, 64, 200, false, false, true, "R16_nosink_wlo64"},
        {16, 16, 0, 10, true, true, true, "R16_noncontig_gap"},
        {131, 32, 0, 150, true, false, false, "R131_odd_tail"},
        {512, 32, 0, 200, true, false, false, "R512_full"},
    };
    EnvGuard g_mq4("BLACKFOLD_DSV41_SA_WIN_MQ4");
    for (const auto& tc : cases) {
      const int rows = tc.rows;
      const int hs = tc.h_stride;
      std::vector<int64_t> hPos(rows);
      int64_t max_pos = tc.pos0;
      for (int r = 0; r < rows; ++r) {
        if (tc.non_contig) {
          hPos[r] = tc.pos0 + static_cast<int64_t>(r) * 75;  // 4-row span = 225 > 192!
        } else {
          hPos[r] = tc.pos0 + r;
        }
        if (hPos[r] > max_pos) max_pos = hPos[r];
      }
      const int wsrc_rows = static_cast<int>(max_pos - tc.wlo + 4);
      std::vector<__nv_bfloat16> hQ(static_cast<size_t>(rows) * hs * HD, f2bf(0.0f));
      std::vector<__nv_bfloat16> hWsrc(static_cast<size_t>(wsrc_rows) * HD);
      for (int r = 0; r < rows; ++r)
        for (int h = 0; h < HL; ++h)
          for (int d = 0; d < HD; ++d) hQ[(r * hs + h) * HD + d] = f2bf(uf(rng));
      for (auto& v : hWsrc) v = f2bf(uf(rng));
      std::vector<float> hSink(HL);
      for (int h = 0; h < HL; ++h) hSink[h] = -1.1f + 0.15f * static_cast<float>(h);
      const int cos_rows = static_cast<int>(max_pos + 16);
      std::vector<float> hCos(static_cast<size_t>(cos_rows) * (RD / 2));
      std::vector<float> hSin(static_cast<size_t>(cos_rows) * (RD / 2));
      for (int p = 0; p < cos_rows; ++p) {
        for (int k = 0; k < RD / 2; ++k) {
          const double inv_f = std::pow(10000.0, -2.0 * static_cast<double>(k) / RD);
          const double ang = static_cast<double>(p) * inv_f;
          hCos[p * (RD / 2) + k] = static_cast<float>(std::cos(ang));
          hSin[p * (RD / 2) + k] = static_cast<float>(std::sin(ang));
        }
      }
      std::vector<int64_t> hWlo(1, tc.wlo);

      std::vector<void*> allocs;
      auto up = [&](const void* src, size_t bytes) -> uint64_t {
        void* p = nullptr;
        cudaMalloc(&p, bytes);
        if (src) cudaMemcpy(p, src, bytes, cudaMemcpyHostToDevice);
        allocs.push_back(p);
        return reinterpret_cast<uint64_t>(p);
      };
      const uint64_t dQ = up(hQ.data(), hQ.size() * 2);
      const uint64_t dWsrc = up(hWsrc.data(), hWsrc.size() * 2);
      const uint64_t dWlo = up(hWlo.data(), 8);
      const uint64_t dPos = up(hPos.data(), hPos.size() * 8);
      const uint64_t dSink = tc.has_sink ? up(hSink.data(), hSink.size() * 4) : 0ull;
      const uint64_t dCos = up(hCos.data(), hCos.size() * 4);
      const uint64_t dSin = up(hSin.data(), hSin.size() * 4);
      const uint64_t dOut0 = up(nullptr, static_cast<size_t>(rows) * hs * HD * 2);
      const uint64_t dOut1 = up(nullptr, static_cast<size_t>(rows) * hs * HD * 2);
      cudaMemset(reinterpret_cast<void*>(dOut0), 0, static_cast<size_t>(rows) * hs * HD * 2);
      cudaMemset(reinterpret_cast<void*>(dOut1), 0, static_cast<size_t>(rows) * hs * HD * 2);

      g_mq4.set("0");
      const int rc0 = launch_dsv41_sparse_attn_prefill_sm120(
          dQ, dWsrc, dWlo, 0, 0, 0, dPos, dSink, dCos, dSin, dOut0, scale, rows, hs, wsrc_rows, 0,
          nullptr);
      g_mq4.set("1");
      const int rc1 = launch_dsv41_sparse_attn_prefill_sm120(
          dQ, dWsrc, dWlo, 0, 0, 0, dPos, dSink, dCos, dSin, dOut1, scale, rows, hs, wsrc_rows, 0,
          nullptr);
      cudaDeviceSynchronize();

      auto dl_live = [&](uint64_t p) {
        std::vector<__nv_bfloat16> b(static_cast<size_t>(rows) * hs * HD);
        cudaMemcpy(b.data(), reinterpret_cast<void*>(p), b.size() * 2, cudaMemcpyDeviceToHost);
        std::vector<float> f(static_cast<size_t>(rows) * HL * HD);
        for (int r = 0; r < rows; ++r)
          for (int h = 0; h < HL; ++h)
            for (int d = 0; d < HD; ++d)
              f[(r * HL + h) * HD + d] = bf2f(b[(r * hs + h) * HD + d]);
        return f;
      };
      auto f0 = dl_live(dOut0);
      auto f1 = dl_live(dOut1);
      bool fin = (rc0 == 0 && rc1 == 0) && all_finite(f1);
      float ma_g = 0.0f;
      const double db_gpu = sqnr_db(f0, f1, ma_g);
      const double cs_gpu = cosine_sim(f0, f1);

      double db_cpu = 120.0, cs_cpu = 1.0;
      if (tc.cpu_ref) {
        std::vector<float> ref(static_cast<size_t>(rows) * HL * HD, 0.0f);
        for (int r = 0; r < rows; ++r) {
          const int64_t qp = hPos[r];
          const int64_t ks = std::max(tc.wlo, qp - (WIN - 1));
          std::vector<int64_t> sr_list;
          for (int64_t kp = ks; kp <= qp; ++kp) {
            const int64_t sr = kp - tc.wlo;
            if (sr >= 0 && sr < wsrc_rows) sr_list.push_back(sr);
          }
          for (int h = 0; h < HL; ++h) {
            std::vector<float> sc(sr_list.size());
            float mx = tc.has_sink ? hSink[h] : -1e38f;
            for (size_t j = 0; j < sr_list.size(); ++j) {
              double dot = 0.0;
              for (int d = 0; d < HD; ++d)
                dot += static_cast<double>(bf2f(hQ[(r * hs + h) * HD + d])) *
                       static_cast<double>(bf2f(hWsrc[sr_list[j] * HD + d]));
              sc[j] = static_cast<float>(dot) * scale;
              if (sc[j] > mx) mx = sc[j];
            }
            double denom = tc.has_sink ? std::exp(static_cast<double>(hSink[h] - mx)) : 0.0;
            std::vector<double> acc(HD, 0.0);
            for (size_t j = 0; j < sr_list.size(); ++j) {
              const double p = std::exp(static_cast<double>(sc[j] - mx));
              denom += p;
              for (int d = 0; d < HD; ++d)
                acc[d] += p * static_cast<double>(bf2f(hWsrc[sr_list[j] * HD + d]));
            }
            const double inv = (denom > 0.0) ? (1.0 / denom) : 0.0;
            std::vector<float> out_h(HD);
            for (int d = 0; d < HD; ++d) out_h[d] = static_cast<float>(acc[d] * inv);
            const int roff = HD - RD;
            for (int k = 0; k < RD / 2; ++k) {
              const float c = hCos[qp * (RD / 2) + k];
              const float s = -hSin[qp * (RD / 2) + k];
              const float a = out_h[roff + 2 * k];
              const float b = out_h[roff + 2 * k + 1];
              out_h[roff + 2 * k] = a * c - b * s;
              out_h[roff + 2 * k + 1] = b * c + a * s;
            }
            for (int d = 0; d < HD; ++d) ref[(r * HL + h) * HD + d] = out_h[d];
          }
        }
        float ma_c = 0.0f;
        db_cpu = sqnr_db(ref, f1, ma_c);
        cs_cpu = cosine_sim(ref, f1);
      }

      std::printf("[Wave2B SA-Win-Mq4 %-18s] vs_mq1=%.2f dB (cos=%.6f) | vs_cpu=%.2f dB (cos=%.6f) "
                  "finite=%d\n",
                  tc.name, db_gpu, cs_gpu, db_cpu, cs_cpu, fin ? 1 : 0);
      for (void* p : allocs) cudaFree(p);
      if (!fin || db_gpu < 45.0 || cs_gpu < 0.99999 || db_cpu < 45.0 || cs_cpu < 0.99999) {
        std::fprintf(stderr, "FAIL: Wave2B SA-Win-Mq4 %s mismatch\n", tc.name);
        return false;
      }
    }
  }
  return true;
}

bool run_waveE_hc_nvfp4_and_prefill_oea_tests(bf::dsv41::Dsv41NativeKernels& nk,
                                              std::mt19937& rng) {
  using namespace bf::dsv41;
  int dev = 0, major = 0;
  if (cudaGetDevice(&dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      major < 12) {
    return true;
  }
  std::uniform_real_distribution<float> uf(-0.75f, 0.75f);
  std::uniform_int_distribution<int> u8(0, 255), us(123, 127), us_fp8(118, 122);
  std::string err;

  // E.1 Fused HC-Pre -> NVFP4 (VEC16_UE4M3) 100% BIT-EXACT parity on BOTH q4 and sf
  //     Covers rows={512, 1024}, d=5120, HasPosted={false, true}, and 4-band nv_row_offset={0,256,512,768}.
  {
    constexpr size_t D = 5120;
    constexpr size_t wide = 4 * D;
    struct HcNvCase {
      size_t rows;
      bool has_posted;
      bool posted_bf16;
      bool banded;
      const char* name;
    };
    const HcNvCase cases[] = {
        {512, false, false, false, "R512_noPost"},
        {512, true, true, false, "R512_postBF16"},
        {1024, true, true, false, "R1024_postBF16"},
        {1024, true, true, true, "R1024_4band_postBF16"},
    };
    for (const auto& tc : cases) {
      const size_t R = tc.rows;
      const size_t q4_bytes = R * (D >> 1);
      const size_t sf_bytes = R * (D >> 4);
      std::vector<void*> allocs;
      auto up = [&](const void* src, size_t bytes) -> uint64_t {
        void* p = nullptr;
        cudaMalloc(&p, bytes);
        if (src) cudaMemcpy(p, src, bytes, cudaMemcpyHostToDevice);
        allocs.push_back(p);
        return reinterpret_cast<uint64_t>(p);
      };

      std::vector<__nv_bfloat16> hH(R * wide), hWhc(24 * wide), hNw(D), hPostBf(R * D);
      std::vector<float> hPreIn(R * 4), hPostIn(R * 4), hCombIn(R * 16), hBase(24), hScale(3);
      for (auto& v : hH) v = f2bf(uf(rng));
      for (auto& v : hWhc) v = f2bf(uf(rng) * 0.25f);
      for (auto& v : hNw) v = f2bf(0.5f + 0.5f * uf(rng));
      for (auto& v : hPostBf) v = f2bf(uf(rng));
      for (auto& v : hPreIn) v = 0.25f + 0.25f * std::fabs(uf(rng));
      for (auto& v : hPostIn) v = 0.5f + 0.25f * std::fabs(uf(rng));
      for (auto& v : hCombIn) v = 0.1f + 0.15f * std::fabs(uf(rng));
      for (auto& v : hBase) v = uf(rng) * 0.2f;
      for (auto& v : hScale) v = 0.05f + 0.05f * std::fabs(uf(rng));

      const uint64_t dHIn = up(hH.data(), hH.size() * 2);
      const uint64_t dHOutRef = up(nullptr, hH.size() * 2);
      const uint64_t dHOutFus = up(nullptr, hH.size() * 2);
      const uint64_t dPosted = up(hPostBf.data(), hPostBf.size() * 2);
      const uint64_t dWhc = up(hWhc.data(), hWhc.size() * 2);
      const uint64_t dNw = up(hNw.data(), hNw.size() * 2);
      const uint64_t dPreIn = up(hPreIn.data(), hPreIn.size() * 4);
      const uint64_t dPostIn = up(hPostIn.data(), hPostIn.size() * 4);
      const uint64_t dCombIn = up(hCombIn.data(), hCombIn.size() * 4);
      const uint64_t dBase = up(hBase.data(), hBase.size() * 4);
      const uint64_t dScale = up(hScale.data(), hScale.size() * 4);
      const uint64_t dXRef = up(nullptr, R * D * 2);
      const uint64_t dXFus = up(nullptr, R * D * 2);
      const uint64_t dPreOut = up(nullptr, R * 4 * 4);
      const uint64_t dPostOut = up(nullptr, R * 4 * 4);
      const uint64_t dCombOut = up(nullptr, R * 16 * 4);
      const uint64_t dWs = up(nullptr, R * 32 * 4);

      const uint64_t dRefQ4 = up(nullptr, q4_bytes);
      const uint64_t dRefSF = up(nullptr, sf_bytes);
      const uint64_t dFusQ4 = up(nullptr, q4_bytes);
      const uint64_t dFusSF = up(nullptr, sf_bytes);
      // Poison fused buffers so any unwritten byte causes immediate bit-exact failure
      cudaMemset(reinterpret_cast<void*>(dFusQ4), 0xAA, q4_bytes);
      cudaMemset(reinterpret_cast<void*>(dFusSF), 0xAA, sf_bytes);

      const int rc0 = launch_hc_fused_pre_tc(
          dHIn, dHOutRef, tc.has_posted, dPosted, dWhc, dScale, dBase, dPreIn, dPostIn, dCombIn,
          dNw, dXRef, dPreOut, dPostOut, dCombOut, dWs, R, D, 4, 1e-6f, 1e-6f, nullptr,
          tc.posted_bf16);
      const bool ok_q =
          Dsv41NativeKernels::quantize_bf16_to_nvfp4(nullptr, dXRef, D, dRefQ4, dRefSF, R, D, err);

      int rc1 = 0;
      if (!tc.banded) {
        rc1 = launch_hc_fused_pre_tc(
            dHIn, dHOutFus, tc.has_posted, dPosted, dWhc, dScale, dBase, dPreIn, dPostIn, dCombIn,
            dNw, dXFus, dPreOut, dPostOut, dCombOut, dWs, R, D, 4, 1e-6f, 1e-6f, nullptr,
            tc.posted_bf16, nullptr, nullptr, nullptr, nullptr, reinterpret_cast<uint8_t*>(dFusQ4),
            reinterpret_cast<uint8_t*>(dFusSF), 0);
      } else {
        for (size_t b = 0; b < 4 && rc1 == 0; ++b) {
          const size_t r0 = b * 256;
          const size_t br = 256;
          rc1 = launch_hc_fused_pre_tc(
              dHIn + r0 * wide * 2, dHOutFus + r0 * wide * 2, tc.has_posted, dPosted + r0 * D * 2,
              dWhc, dScale, dBase, dPreIn + r0 * 4 * 4, dPostIn + r0 * 4 * 4,
              dCombIn + r0 * 16 * 4, dNw, dXFus + r0 * D * 2, dPreOut + r0 * 4 * 4,
              dPostOut + r0 * 4 * 4, dCombOut + r0 * 16 * 4, dWs, br, D, 4, 1e-6f, 1e-6f, nullptr,
              tc.posted_bf16, nullptr, nullptr, nullptr, nullptr,
              reinterpret_cast<uint8_t*>(dFusQ4), reinterpret_cast<uint8_t*>(dFusSF), r0);
        }
      }
      cudaDeviceSynchronize();

      auto dl8 = [&](uint64_t p, size_t n) {
        std::vector<uint8_t> v(n);
        cudaMemcpy(v.data(), reinterpret_cast<void*>(p), n, cudaMemcpyDeviceToHost);
        return v;
      };
      const bool x_eq = (dl8(dXRef, R * D * 2) == dl8(dXFus, R * D * 2));
      const bool h_eq =
          !tc.has_posted || (dl8(dHOutRef, hH.size() * 2) == dl8(dHOutFus, hH.size() * 2));
      const bool q4_eq = (dl8(dRefQ4, q4_bytes) == dl8(dFusQ4, q4_bytes));
      const bool sf_eq = (dl8(dRefSF, sf_bytes) == dl8(dFusSF, sf_bytes));
      std::printf("[WaveE HC-Pre->NVFP4 %-20s] rc=(%d,%d) x_eq=%d h_eq=%d q4_eq=%d sf_eq=%d\n",
                  tc.name, rc0, rc1, x_eq ? 1 : 0, h_eq ? 1 : 0, q4_eq ? 1 : 0, sf_eq ? 1 : 0);
      if (rc0 != 0 || rc1 != 0 || !ok_q || !x_eq || !h_eq || !q4_eq || !sf_eq) {
        for (void* p : allocs) cudaFree(p);
        std::fprintf(stderr, "FAIL: WaveE HC-Pre->NVFP4 bit-exact mismatch on %s\n", tc.name);
        return false;
      }

      // On final 4-band case, also verify end-to-end prepare_fused_hc_nvfp4 + mark_fused_hc_nvfp4
      // + nk.linear(..., reuse_x_q8=true) matches reuse_x_q8=false BIT-EXACT!
      if (tc.banded) {
        constexpr size_t N_out = 1280;
        std::vector<uint8_t> hW(N_out * D), hS((N_out / 32) * (D / 32));
        for (auto& b : hW) b = static_cast<uint8_t>(u8(rng));
        for (auto& b : hS) b = static_cast<uint8_t>(us_fp8(rng));
        const uint64_t dW = up(hW.data(), hW.size());
        const uint64_t dS = up(hS.data(), hS.size());
        const size_t n_pad128 = ((N_out + 127) / 128) * 128;
        const size_t kb_pad4 = (((D >> 4) + 3) / 4) * 4;
        const uint64_t dWNvQ = up(nullptr, N_out * (D >> 1));
        const uint64_t dWNvS = up(nullptr, n_pad128 * kb_pad4);
        const uint64_t dYFresh = up(nullptr, R * N_out * 2);
        const uint64_t dYReuse = up(nullptr, R * N_out * 2);
        if (!Dsv41NativeKernels::quantize_fp8_32x32_to_nvfp4_ue4m3(nullptr, dW, dS, dWNvQ, dWNvS,
                                                                   N_out, D, err)) {
          for (void* p : allocs) cudaFree(p);
          std::fprintf(stderr, "FAIL: WaveE quantize_fp8_32x32_to_nvfp4_ue4m3: %s\n", err.c_str());
          return false;
        }
        Dsv41Linear lin{};
        lin.words = dW;
        lin.scales = dS;
        lin.k = static_cast<uint32_t>(D);
        lin.n = static_cast<uint32_t>(N_out);
        lin.fmt = 1;
        lin.nvfp4_words = dWNvQ;
        lin.nvfp4_scales = dWNvS;

        uint8_t *ws_q4 = nullptr, *ws_sf = nullptr;
        const bool prep_ok = nk.prepare_fused_hc_nvfp4(nullptr, R, D, &ws_q4, &ws_sf) &&
                             ws_q4 != nullptr && ws_sf != nullptr;
        int rc_ws = 0;
        if (prep_ok) {
          for (size_t b = 0; b < 4 && rc_ws == 0; ++b) {
            const size_t r0 = b * 256;
            rc_ws = launch_hc_fused_pre_tc(
                dHIn + r0 * wide * 2, dHOutFus + r0 * wide * 2, true, dPosted + r0 * D * 2, dWhc,
                dScale, dBase, dPreIn + r0 * 4 * 4, dPostIn + r0 * 4 * 4, dCombIn + r0 * 16 * 4,
                dNw, dXFus + r0 * D * 2, dPreOut + r0 * 4 * 4, dPostOut + r0 * 4 * 4,
                dCombOut + r0 * 16 * 4, dWs, 256, D, 4, 1e-6f, 1e-6f, nullptr, true, nullptr,
                nullptr, nullptr, nullptr, ws_q4, ws_sf, r0);
          }
          nk.mark_fused_hc_nvfp4(nullptr, dXFus, R, D);
        }
        const bool lin_reuse_ok =
            prep_ok && rc_ws == 0 &&
            nk.linear(nullptr, lin, dXFus, D, dYReuse, N_out, Exl3DType::BF16, R, 0, nullptr, err,
                      /*reuse_x_q8=*/true);
        const bool lin_fresh_ok =
            nk.linear(nullptr, lin, dXFus, D, dYFresh, N_out, Exl3DType::BF16, R, 0, nullptr, err,
                      /*reuse_x_q8=*/false);
        cudaDeviceSynchronize();
        const bool y_eq = (dl8(dYFresh, R * N_out * 2) == dl8(dYReuse, R * N_out * 2));
        std::printf("[WaveE HC-Pre->NVFP4 Linear Reuse] prep=%d rc=%d ok=(%d,%d) y_bit_eq=%d\n",
                    prep_ok ? 1 : 0, rc_ws, lin_reuse_ok ? 1 : 0, lin_fresh_ok ? 1 : 0,
                    y_eq ? 1 : 0);
        if (!prep_ok || rc_ws != 0 || !lin_reuse_ok || !lin_fresh_ok || !y_eq) {
          for (void* p : allocs) cudaFree(p);
          std::fprintf(stderr, "FAIL: WaveE HC-Pre->NVFP4 linear reuse mismatch\n");
          return false;
        }
      }
      for (void* p : allocs) cudaFree(p);
    }

    // Verify prepare_fused_hc_nvfp4 guards: force_exact_moe, env=0, unaligned rows
    uint8_t *qnv = nullptr, *snv = nullptr;
    Dsv41NativeKernels::set_force_exact_moe(true);
    const bool exact_blk = !nk.prepare_fused_hc_nvfp4(nullptr, 512, 5120, &qnv, &snv);
    Dsv41NativeKernels::set_force_exact_moe(false);
    EnvGuard g_hcnv("BLACKFOLD_DSV41_HC_FUSED_NVFP4");
    g_hcnv.set("0");
    const bool env_blk = !nk.prepare_fused_hc_nvfp4(nullptr, 512, 5120, &qnv, &snv);
    g_hcnv.set("1");
    const bool unaligned_blk = !nk.prepare_fused_hc_nvfp4(nullptr, 528, 5120, &qnv, &snv);
    const bool small_blk = !nk.prepare_fused_hc_nvfp4(nullptr, 256, 5120, &qnv, &snv);
    nk.invalidate_quant_cache();
    std::printf("[WaveE HC-Pre->NVFP4 Guards] exact=%d env0=%d unaligned=%d small=%d\n",
                exact_blk ? 1 : 0, env_blk ? 1 : 0, unaligned_blk ? 1 : 0, small_blk ? 1 : 0);
    if (!exact_blk || !env_blk || !unaligned_blk || !small_blk) {
      std::fprintf(stderr, "FAIL: WaveE HC-Pre->NVFP4 guard check failed\n");
      return false;
    }
  }

  // E.2 Prefill OEA (launch_oea_prune_pick + Dsv41NativeKernels::experts at R=4096, E=384, out_bf16=true)
  {
    constexpr int R = 4096, E = 384, H = 5120, W = 576, top_k = 6, slots = top_k + 1;
    constexpr float swiglu_limit = 10.0f;
    std::vector<void*> allocs;
    auto alloc_z = [&](size_t bytes, uint8_t pat) -> uint64_t {
      void* p = nullptr;
      cudaMalloc(&p, bytes);
      cudaMemset(p, pat, bytes);
      allocs.push_back(p);
      return reinterpret_cast<uint64_t>(p);
    };

    const size_t w13_bytes = static_cast<size_t>(E) * W * (H / 2);
    const size_t s13_bytes = static_cast<size_t>(E) * W * (H / 32);
    const size_t w2_bytes = static_cast<size_t>(E) * H * (W / 2);
    const size_t s2_bytes = static_cast<size_t>(E) * H * (W / 32);

    // Fill distinct varied weights across experts so pruned vs unpruned exercises real dot products
    constexpr int kPatCount = 16;
    const size_t exp_w13_bytes = static_cast<size_t>(W) * (H / 2);
    const size_t exp_s13_bytes = static_cast<size_t>(W) * (H / 32);
    const size_t exp_w2_bytes = static_cast<size_t>(H) * (W / 2);
    const size_t exp_s2_bytes = static_cast<size_t>(H) * (W / 32);
    std::vector<uint8_t> hPatW1(exp_w13_bytes), hPatW3(exp_w13_bytes), hPatW2(exp_w2_bytes);
    std::vector<uint8_t> hPatS1(exp_s13_bytes), hPatS2(exp_s2_bytes);
    for (size_t i = 0; i < exp_w13_bytes; ++i) {
      hPatW1[i] = static_cast<uint8_t>((i * 73u + 19u) & 0xFFu);
      hPatW3[i] = static_cast<uint8_t>((i * 131u + 7u) & 0xFFu);
    }
    for (size_t i = 0; i < exp_w2_bytes; ++i) {
      hPatW2[i] = static_cast<uint8_t>((i * 53u + 97u) & 0xFFu);
    }
    for (size_t i = 0; i < exp_s13_bytes; ++i) hPatS1[i] = static_cast<uint8_t>(123u + (i % 5u));
    for (size_t i = 0; i < exp_s2_bytes; ++i) hPatS2[i] = static_cast<uint8_t>(123u + (i % 5u));

    Dsv41Experts ex{};
    ex.is_native = true;
    ex.count = E + 1;
    ex.dims = H;
    ex.width = W;
    ex.mxfp4_w1 = alloc_z(w13_bytes, 0);
    ex.mxfp4_s1 = alloc_z(s13_bytes, 125);
    ex.mxfp4_w3 = alloc_z(w13_bytes, 0);
    ex.mxfp4_s3 = alloc_z(s13_bytes, 125);
    ex.mxfp4_w2 = alloc_z(w2_bytes, 0);
    ex.mxfp4_s2 = alloc_z(s2_bytes, 125);
    for (int e = 0; e < E; ++e) {
      const size_t shift13 = static_cast<size_t>((e % kPatCount) * 4096) % exp_w13_bytes;
      const size_t shift2 = static_cast<size_t>((e % kPatCount) * 4096) % exp_w2_bytes;
      auto copy_rot = [](uint64_t dst_base, size_t exp_idx, const std::vector<uint8_t>& pat,
                         size_t shift) {
        uint8_t* dst = reinterpret_cast<uint8_t*>(dst_base) + exp_idx * pat.size();
        const size_t tail = pat.size() - shift;
        cudaMemcpy(dst, pat.data() + shift, tail, cudaMemcpyHostToDevice);
        if (shift > 0) cudaMemcpy(dst + tail, pat.data(), shift, cudaMemcpyHostToDevice);
      };
      copy_rot(ex.mxfp4_w1, static_cast<size_t>(e), hPatW1, shift13);
      copy_rot(ex.mxfp4_w3, static_cast<size_t>(e), hPatW3, shift13);
      copy_rot(ex.mxfp4_w2, static_cast<size_t>(e), hPatW2, shift2);
      cudaMemcpy(reinterpret_cast<uint8_t*>(ex.mxfp4_s1) + static_cast<size_t>(e) * exp_s13_bytes,
                 hPatS1.data(), exp_s13_bytes, cudaMemcpyHostToDevice);
      cudaMemcpy(reinterpret_cast<uint8_t*>(ex.mxfp4_s3) + static_cast<size_t>(e) * exp_s13_bytes,
                 hPatS1.data(), exp_s13_bytes, cudaMemcpyHostToDevice);
      cudaMemcpy(reinterpret_cast<uint8_t*>(ex.mxfp4_s2) + static_cast<size_t>(e) * exp_s2_bytes,
                 hPatS2.data(), exp_s2_bytes, cudaMemcpyHostToDevice);
    }

    std::vector<__nv_bfloat16> hX(static_cast<size_t>(R) * H);
    for (auto& v : hX) v = f2bf(uf(rng));
    std::vector<int32_t> hPick(static_cast<size_t>(R) * slots);
    std::vector<float> hWts(static_cast<size_t>(R) * slots);
    std::uniform_int_distribution<int> ue(0, E - 1);
    const float decays[3] = {1.15f, 0.80f, 0.40f};
    for (int r = 0; r < R; ++r) {
      int used[top_k];
      float sum = 0.0f;
      const float alpha = decays[r % 3];
      for (int s = 0; s < top_k; ++s) {
        int e = (r * 7 + s * 61 + ue(rng)) % E;
        for (int j = 0; j < s; ++j) {
          if (used[j] == e) {
            e = (e + 1) % E;
            j = -1;
          }
        }
        used[s] = e;
        hPick[static_cast<size_t>(r) * slots + s] = e;
        const float w = std::exp(-alpha * static_cast<float>(s));
        hWts[static_cast<size_t>(r) * slots + s] = w;
        sum += w;
      }
      for (int s = 0; s < top_k; ++s) hWts[static_cast<size_t>(r) * slots + s] /= sum;
      hPick[static_cast<size_t>(r) * slots + top_k] = E;
      hWts[static_cast<size_t>(r) * slots + top_k] = 1.0f;
    }

    auto up = [&](const void* src, size_t bytes) -> uint64_t {
      void* p = nullptr;
      cudaMalloc(&p, bytes);
      if (src) cudaMemcpy(p, src, bytes, cudaMemcpyHostToDevice);
      allocs.push_back(p);
      return reinterpret_cast<uint64_t>(p);
    };
    const uint64_t dX = up(hX.data(), hX.size() * 2);
    const uint64_t dPickUn = up(hPick.data(), hPick.size() * 4);
    const uint64_t dWtsUn = up(hWts.data(), hWts.size() * 4);
    const uint64_t dPickPr = up(hPick.data(), hPick.size() * 4);
    const uint64_t dWtsPr = up(hWts.data(), hWts.size() * 4);
    const uint64_t dOutUn = up(nullptr, static_cast<size_t>(R) * H * 2);
    const uint64_t dOutPr = up(nullptr, static_cast<size_t>(R) * H * 2);
    const uint64_t dScratch = up(nullptr, static_cast<size_t>(R) * slots * W * 2);

    const bool ok_un = nk.experts(nullptr, ex, dX, H, dPickUn, dWtsUn, dOutUn, dScratch, R, slots,
                                  swiglu_limit, err, 0, /*out_bf16=*/true);
    const int rc_oea = launch_oea_prune_pick(dPickPr, dWtsPr, R, slots, top_k, 3, 0.85f, true,
                                             nullptr);
    const bool ok_pr =
        ok_un && rc_oea == 0 &&
        nk.experts(nullptr, ex, dX, H, dPickPr, dWtsPr, dOutPr, dScratch, R, slots, swiglu_limit,
                   err, 0, /*out_bf16=*/true);

    // Verify honest Prefill OEA parity under force_exact_moe=true (exact BF16 TC path used by
    // echo=true prompt logprobs): both unpruned and pruned (pick == -1) run cleanly and match!
    constexpr int R_ex = 256;
    const uint64_t dOutExactUn = up(nullptr, static_cast<size_t>(R_ex) * H * 4);
    const uint64_t dOutExactPr = up(nullptr, static_cast<size_t>(R_ex) * H * 4);
    Dsv41NativeKernels::set_force_exact_moe(true);
    const bool exact_flag_on = Dsv41NativeKernels::force_exact_moe();
    const bool ok_exact_un =
        nk.experts(nullptr, ex, dX, H, dPickUn, dWtsUn, dOutExactUn, dScratch, R_ex, slots,
                   swiglu_limit, err, 0, /*out_bf16=*/false);
    const bool ok_exact_pr =
        ok_exact_un &&
        nk.experts(nullptr, ex, dX, H, dPickPr, dWtsPr, dOutExactPr, dScratch, R_ex, slots,
                   swiglu_limit, err, 0, /*out_bf16=*/false);
    Dsv41NativeKernels::set_force_exact_moe(false);
    const bool exact_flag_off = !Dsv41NativeKernels::force_exact_moe();
    cudaDeviceSynchronize();

    std::vector<int32_t> gotPick(static_cast<size_t>(R) * slots);
    std::vector<__nv_bfloat16> hOutUn(static_cast<size_t>(R) * H),
        hOutPr(static_cast<size_t>(R) * H);
    std::vector<float> hOutExUn(static_cast<size_t>(R_ex) * H),
        hOutExPr(static_cast<size_t>(R_ex) * H);
    cudaMemcpy(gotPick.data(), reinterpret_cast<void*>(dPickPr), gotPick.size() * 4,
               cudaMemcpyDeviceToHost);
    cudaMemcpy(hOutUn.data(), reinterpret_cast<void*>(dOutUn), hOutUn.size() * 2,
               cudaMemcpyDeviceToHost);
    cudaMemcpy(hOutPr.data(), reinterpret_cast<void*>(dOutPr), hOutPr.size() * 2,
               cudaMemcpyDeviceToHost);
    cudaMemcpy(hOutExUn.data(), reinterpret_cast<void*>(dOutExactUn), hOutExUn.size() * 4,
               cudaMemcpyDeviceToHost);
    cudaMemcpy(hOutExPr.data(), reinterpret_cast<void*>(dOutExactPr), hOutExPr.size() * 4,
               cudaMemcpyDeviceToHost);

    size_t active_pairs = 0;
    bool shared_intact = true;
    for (int r = 0; r < R; ++r) {
      int row_kept = 0;
      for (int s = 0; s < top_k; ++s) {
        if (gotPick[static_cast<size_t>(r) * slots + s] >= 0) ++row_kept;
      }
      if (row_kept < 3 || gotPick[static_cast<size_t>(r) * slots + top_k] != E) {
        shared_intact = false;
      }
      active_pairs += static_cast<size_t>(row_kept);
    }
    std::vector<float> fUn(hOutUn.size()), fPr(hOutPr.size());
    bool all_fin = true;
    for (size_t i = 0; i < fUn.size(); ++i) {
      fUn[i] = bf2f(hOutUn[i]);
      fPr[i] = bf2f(hOutPr[i]);
      if (!std::isfinite(fUn[i]) || !std::isfinite(fPr[i])) all_fin = false;
    }
    for (size_t i = 0; i < hOutExPr.size(); ++i) {
      if (!std::isfinite(hOutExUn[i]) || !std::isfinite(hOutExPr[i])) all_fin = false;
    }
    std::vector<float> fPrSlice(fPr.begin(), fPr.begin() + static_cast<ptrdiff_t>(R_ex * H));
    const double cos_v = cosine_sim(fUn, fPr);
    const double cos_ex = cosine_sim(hOutExUn, hOutExPr);
    const double cos_w4_vs_ex = cosine_sim(hOutExPr, fPrSlice);
    const double active_pct =
        100.0 * static_cast<double>(active_pairs) / static_cast<double>(R * top_k);
    std::printf("[WaveE Prefill OEA R=%d E=%d] ok=(%d,%d,%d,%d) active=%zu/%d (%.1f%%) "
                "cos_w4=%.5f cos_exact=%.5f cos_w4_vs_exact=%.5f finite=%d shared_intact=%d\n",
                R, E, ok_un ? 1 : 0, ok_pr ? 1 : 0, ok_exact_un ? 1 : 0, ok_exact_pr ? 1 : 0,
                active_pairs, R * top_k, active_pct, cos_v, cos_ex, cos_w4_vs_ex,
                all_fin ? 1 : 0, shared_intact ? 1 : 0);
    for (void* p : allocs) cudaFree(p);
    if (!ok_un || rc_oea != 0 || !ok_pr || !ok_exact_un || !ok_exact_pr || !exact_flag_on ||
        !exact_flag_off || !all_fin || !shared_intact ||
        active_pairs >= static_cast<size_t>(R * top_k) ||
        active_pairs < static_cast<size_t>(R * 3) || cos_v < 0.99 || cos_ex < 0.99 ||
        cos_w4_vs_ex < 0.94) {
      std::fprintf(stderr,
                   "FAIL: WaveE Prefill OEA test failed (cos_w4=%.5f cos_ex=%.5f w4_vs_ex=%.5f "
                   "active=%zu)\n",
                   cos_v, cos_ex, cos_w4_vs_ex, active_pairs);
      return false;
    }
  }
  return true;
}

void run_cycle4_silicon_microbench(bf::dsv41::Dsv41NativeKernels& nk) {
  using namespace bf::dsv41;
  int dev = 0, major = 0;
  if (cudaGetDevice(&dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      major < 12) {
    return;
  }
  std::string err;
  cudaEvent_t ev0 = nullptr, ev1 = nullptr;
  cudaEventCreate(&ev0);
  cudaEventCreate(&ev1);

  // (a) Dense Prefill GEMM: H_32 MXFP4 (BK=128 ldmatrix) vs MXFP8 (ldmatrix)
  //     Tests both K=2048 (wo_b, K%128==0) and K=576 (sh_w2, K%128==64) for reuse_x=0 & reuse_x=1!
  struct DenseBenchShape {
    int M, N, K;
  };
  const DenseBenchShape dense_shapes[] = {
      {16384, 5120, 2048},
      {16384, 5120, 576},
  };
  for (const auto& ds : dense_shapes) {
    const int M = ds.M, N = ds.N, K = ds.K;
    void *dW = nullptr, *dS = nullptr, *dPf4W = nullptr, *dPf4S = nullptr;
    void *dX = nullptr, *dY = nullptr;
    if (cudaMalloc(&dW, static_cast<size_t>(N) * K) == cudaSuccess &&
        cudaMalloc(&dS, static_cast<size_t>(N / 32) * (K / 32)) == cudaSuccess &&
        cudaMalloc(&dPf4W, static_cast<size_t>(N) * (K / 2)) == cudaSuccess &&
        cudaMalloc(&dPf4S, static_cast<size_t>(N) * (K / 32)) == cudaSuccess &&
        cudaMalloc(&dX, static_cast<size_t>(M) * K * 2) == cudaSuccess &&
        cudaMalloc(&dY, static_cast<size_t>(M) * N * 2) == cudaSuccess) {
      cudaMemset(dW, 0x38, static_cast<size_t>(N) * K);
      cudaMemset(dS, 127, static_cast<size_t>(N / 32) * (K / 32));
      cudaMemset(dX, 0x3F, static_cast<size_t>(M) * K * 2);
      Dsv41NativeKernels::quantize_fp8_32x32_to_mxfp4_h32_ue8m0(
          nullptr, reinterpret_cast<uint64_t>(dW), reinterpret_cast<uint64_t>(dS),
          reinterpret_cast<uint64_t>(dPf4W), reinterpret_cast<uint64_t>(dPf4S), N, K, err);

      Dsv41Linear lin{};
      lin.words = reinterpret_cast<uint64_t>(dW);
      lin.scales = reinterpret_cast<uint64_t>(dS);
      lin.pf4_words = reinterpret_cast<uint64_t>(dPf4W);
      lin.pf4_scales = reinterpret_cast<uint64_t>(dPf4S);
      lin.n = N;
      lin.k = K;
      lin.fmt = 1;

      EnvGuard g_pf_dense("BLACKFOLD_DSV41_PREFILL_DENSE_FP4");
      auto time_gemm = [&](const char* pf4_val, bool reuse_x) -> float {
        g_pf_dense.set(pf4_val);
        // Prime quant cache once for reuse_x=true
        nk.linear(nullptr, lin, reinterpret_cast<uint64_t>(dX), K, reinterpret_cast<uint64_t>(dY),
                  N, Exl3DType::BF16, M, 0, nullptr, err, false);
        for (int i = 0; i < 3; ++i) {
          nk.linear(nullptr, lin, reinterpret_cast<uint64_t>(dX), K, reinterpret_cast<uint64_t>(dY),
                    N, Exl3DType::BF16, M, 0, nullptr, err, reuse_x);
        }
        cudaDeviceSynchronize();
        constexpr int kIters = 10;
        cudaEventRecord(ev0, nullptr);
        for (int i = 0; i < kIters; ++i) {
          nk.linear(nullptr, lin, reinterpret_cast<uint64_t>(dX), K, reinterpret_cast<uint64_t>(dY),
                    N, Exl3DType::BF16, M, 0, nullptr, err, reuse_x);
        }
        cudaEventRecord(ev1, nullptr);
        cudaEventSynchronize(ev1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        return ms / static_cast<float>(kIters);
      };

      const double flops = 2.0 * static_cast<double>(M) * N * K;
      for (bool reuse_x : {false, true}) {
        const float ms_fp8 = time_gemm("0", reuse_x);
        const float ms_fp4 = time_gemm("1", reuse_x);
        const double tf_fp8 = flops / (static_cast<double>(ms_fp8) * 1e9);
        const double tf_fp4 = flops / (static_cast<double>(ms_fp4) * 1e9);
        std::printf(
            "[Cycle5 Microbench Dense M=%d N=%d K=%4d reuse_x=%d] MXFP8=%.3f ms (%.1f TFLOPS) | "
            "H32-MXFP4-BK128=%.3f ms (%.1f TFLOPS) | speedup=%.2fx\n",
            M, N, K, reuse_x ? 1 : 0, ms_fp8, tf_fp8, ms_fp4, tf_fp4,
            (ms_fp4 > 0.0f) ? (ms_fp8 / ms_fp4) : 0.0f);
      }
    }
    if (dW) cudaFree(dW);
    if (dS) cudaFree(dS);
    if (dPf4W) cudaFree(dPf4W);
    if (dPf4S) cudaFree(dPf4S);
    if (dX) cudaFree(dX);
    if (dY) cudaFree(dY);
  }

  // (b) Routed MoE: W4A4 BM=128 BK=128 vs W4A8 BM=128 at exact DeepSeek-V4.1 TP=4 dims (H=5120, W=576, top_k=6)
  size_t free_b = 0, total_b = 0;
  cudaMemGetInfo(&free_b, &total_b);
  struct MoeBenchCase {
    int E;
    int R;
    const char* label;
  };
  const MoeBenchCase cases[] = {
      {128, 2048, "E128-R2048 H5120 W576 (96 tok/exp)"},
      {128, 8192, "E128-R8192 H5120 W576 (384 tok/exp)"},
      {128, 16384, "E128-R16384 H5120 W576 (768 tok/exp)"},
  };
  for (const auto& mc : cases) {
    const int E = mc.E, R = mc.R, H = 5120, W = 576, top_k = 6, slots = top_k + 1;
    const size_t w_bytes = static_cast<size_t>(E) * W * (H / 2) * 3ull;
    const size_t act_bytes = static_cast<size_t>(R) * (H * 6ull + static_cast<size_t>(slots) * W * 2ull);
    if ((w_bytes + act_bytes) * 2 > free_b) continue;

    void *dW1 = nullptr, *dS1 = nullptr, *dW3 = nullptr, *dS3 = nullptr, *dW2 = nullptr, *dS2 = nullptr;
    void *dX = nullptr, *dPick = nullptr, *dWts = nullptr, *dOut = nullptr, *dScr = nullptr;
    if (cudaMalloc(&dW1, static_cast<size_t>(E) * W * (H / 2)) == cudaSuccess &&
        cudaMalloc(&dS1, static_cast<size_t>(E) * W * (H / 32)) == cudaSuccess &&
        cudaMalloc(&dW3, static_cast<size_t>(E) * W * (H / 2)) == cudaSuccess &&
        cudaMalloc(&dS3, static_cast<size_t>(E) * W * (H / 32)) == cudaSuccess &&
        cudaMalloc(&dW2, static_cast<size_t>(E) * H * (W / 2)) == cudaSuccess &&
        cudaMalloc(&dS2, static_cast<size_t>(E) * H * (W / 32)) == cudaSuccess &&
        cudaMalloc(&dX, static_cast<size_t>(R) * H * 2) == cudaSuccess &&
        cudaMalloc(&dPick, static_cast<size_t>(R) * slots * 4) == cudaSuccess &&
        cudaMalloc(&dWts, static_cast<size_t>(R) * slots * 4) == cudaSuccess &&
        cudaMalloc(&dOut, static_cast<size_t>(R) * H * 4) == cudaSuccess &&
        cudaMalloc(&dScr, static_cast<size_t>(R) * slots * W * 2) == cudaSuccess) {
      cudaMemset(dW1, 0x22, static_cast<size_t>(E) * W * (H / 2));
      cudaMemset(dS1, 127, static_cast<size_t>(E) * W * (H / 32));
      cudaMemset(dW3, 0x22, static_cast<size_t>(E) * W * (H / 2));
      cudaMemset(dS3, 127, static_cast<size_t>(E) * W * (H / 32));
      cudaMemset(dW2, 0x22, static_cast<size_t>(E) * H * (W / 2));
      cudaMemset(dS2, 127, static_cast<size_t>(E) * H * (W / 32));
      cudaMemset(dX, 0x3F, static_cast<size_t>(R) * H * 2);

      std::vector<int32_t> hPick(static_cast<size_t>(R) * slots);
      std::vector<float> hWts(static_cast<size_t>(R) * slots, 1.0f / static_cast<float>(top_k));
      for (int r = 0; r < R; ++r) {
        for (int s = 0; s < top_k; ++s) {
          hPick[static_cast<size_t>(r) * slots + s] = (r * top_k + s) % E;
        }
        hPick[static_cast<size_t>(r) * slots + top_k] = E;
        hWts[static_cast<size_t>(r) * slots + top_k] = 1.0f;
      }
      cudaMemcpy(dPick, hPick.data(), hPick.size() * 4, cudaMemcpyHostToDevice);
      cudaMemcpy(dWts, hWts.data(), hWts.size() * 4, cudaMemcpyHostToDevice);

      Dsv41Experts ex{};
      ex.is_native = true;
      ex.count = static_cast<uint32_t>(E + 1);
      ex.dims = static_cast<uint32_t>(H);
      ex.width = static_cast<uint32_t>(W);
      ex.mxfp4_w1 = reinterpret_cast<uint64_t>(dW1);
      ex.mxfp4_s1 = reinterpret_cast<uint64_t>(dS1);
      ex.mxfp4_w3 = reinterpret_cast<uint64_t>(dW3);
      ex.mxfp4_s3 = reinterpret_cast<uint64_t>(dS3);
      ex.mxfp4_w2 = reinterpret_cast<uint64_t>(dW2);
      ex.mxfp4_s2 = reinterpret_cast<uint64_t>(dS2);

      EnvGuard g_pf_w4a4("BLACKFOLD_DSV41_PREFILL_W4A4");
      EnvGuard g_w2_dir("BLACKFOLD_DSV41_W2_DIRECT_BF16");
      EnvGuard g_w2_cg("BLACKFOLD_DSV41_W2_COL_GROUP");
      auto time_moe = [&](const char* w4a4_val, const char* dir_val, const char* cg_val,
                          bool out_bf16) -> float {
        g_pf_w4a4.set(w4a4_val);
        g_w2_dir.set(dir_val);
        g_w2_cg.set(cg_val);
        for (int i = 0; i < 3; ++i) {
          nk.experts(nullptr, ex, reinterpret_cast<uint64_t>(dX), H,
                     reinterpret_cast<uint64_t>(dPick), reinterpret_cast<uint64_t>(dWts),
                     reinterpret_cast<uint64_t>(dOut), reinterpret_cast<uint64_t>(dScr), R, slots,
                     10.0f, err, 0, out_bf16);
        }
        cudaDeviceSynchronize();
        constexpr int kIters = 10;
        cudaEventRecord(ev0, nullptr);
        for (int i = 0; i < kIters; ++i) {
          nk.experts(nullptr, ex, reinterpret_cast<uint64_t>(dX), H,
                     reinterpret_cast<uint64_t>(dPick), reinterpret_cast<uint64_t>(dWts),
                     reinterpret_cast<uint64_t>(dOut), reinterpret_cast<uint64_t>(dScr), R, slots,
                     10.0f, err, 0, out_bf16);
        }
        cudaEventRecord(ev1, nullptr);
        cudaEventSynchronize(ev1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        return ms / static_cast<float>(kIters);
      };

      const float ms_pair = time_moe("1", "0", "1", true);
      const float ms_cg1 = time_moe("1", "1", "1", true);
      const float ms_cg4 = time_moe("1", "1", "4", true);
      std::printf(
          "[Cycle8 Microbench MoE %s] Pair=%.3f ms | Direct(cg=1)=%.3f ms | "
          "Direct(cg=4)=%.3f ms (%.2fx vs Pair, %.2fx vs cg=1)\n",
          mc.label, ms_pair, ms_cg1, ms_cg4,
          (ms_cg4 > 0.0f) ? (ms_pair / ms_cg4) : 0.0f,
          (ms_cg4 > 0.0f) ? (ms_cg1 / ms_cg4) : 0.0f);
    }
    if (dW1) cudaFree(dW1);
    if (dS1) cudaFree(dS1);
    if (dW3) cudaFree(dW3);
    if (dS3) cudaFree(dS3);
    if (dW2) cudaFree(dW2);
    if (dS2) cudaFree(dS2);
    if (dX) cudaFree(dX);
    if (dPick) cudaFree(dPick);
    if (dWts) cudaFree(dWts);
    if (dOut) cudaFree(dOut);
    if (dScr) cudaFree(dScr);
  }

  // (c) Native SM121a Sparse Attention Prefill (R=2048, n_idx=512, WIN=128, hl=16, hd=512)
  {
    const int R = 2048, hl = 16, h_stride = 32, hd = 512, rd = 64, n_idx = 512, n_comp = 4096;
    const int wsrc_rows = R + 128;
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    void *dQ = nullptr, *dWsrc = nullptr, *dWlo = nullptr, *dCC = nullptr, *dCS = nullptr;
    void *dIdx = nullptr, *dPos = nullptr, *dSink = nullptr, *dCos = nullptr, *dSin = nullptr;
    void* dOut = nullptr;
    if (cudaMalloc(&dQ, static_cast<size_t>(R) * h_stride * hd * 2) == cudaSuccess &&
        cudaMalloc(&dWsrc, static_cast<size_t>(wsrc_rows) * hd * 2) == cudaSuccess &&
        cudaMalloc(&dWlo, sizeof(int64_t)) == cudaSuccess &&
        cudaMalloc(&dCC, static_cast<size_t>(n_comp) * 256) == cudaSuccess &&
        cudaMalloc(&dCS, static_cast<size_t>(n_comp) * 32) == cudaSuccess &&
        cudaMalloc(&dIdx, static_cast<size_t>(R) * n_idx * sizeof(int64_t)) == cudaSuccess &&
        cudaMalloc(&dPos, static_cast<size_t>(R) * sizeof(int64_t)) == cudaSuccess &&
        cudaMalloc(&dSink, static_cast<size_t>(hl) * sizeof(float)) == cudaSuccess &&
        cudaMalloc(&dCos, static_cast<size_t>(R + 256) * (rd / 2) * sizeof(float)) == cudaSuccess &&
        cudaMalloc(&dSin, static_cast<size_t>(R + 256) * (rd / 2) * sizeof(float)) == cudaSuccess &&
        cudaMalloc(&dOut, static_cast<size_t>(R) * h_stride * hd * 2) == cudaSuccess) {
      cudaMemset(dQ, 0x3F, static_cast<size_t>(R) * h_stride * hd * 2);
      cudaMemset(dWsrc, 0x3F, static_cast<size_t>(wsrc_rows) * hd * 2);
      const int64_t wlo_val = 0;
      cudaMemcpy(dWlo, &wlo_val, sizeof(int64_t), cudaMemcpyHostToDevice);
      cudaMemset(dCC, 0x22, static_cast<size_t>(n_comp) * 256);
      cudaMemset(dCS, 0x38, static_cast<size_t>(n_comp) * 32);
      std::vector<int64_t> hIdx(static_cast<size_t>(R) * n_idx);
      std::vector<int64_t> hPos(R);
      for (int r = 0; r < R; ++r) {
        hPos[r] = 128 + r;
        for (int ci = 0; ci < n_idx; ++ci) {
          hIdx[static_cast<size_t>(r) * n_idx + ci] = (r * 13 + ci * 7) % n_comp;
        }
      }
      cudaMemcpy(dIdx, hIdx.data(), hIdx.size() * sizeof(int64_t), cudaMemcpyHostToDevice);
      cudaMemcpy(dPos, hPos.data(), hPos.size() * sizeof(int64_t), cudaMemcpyHostToDevice);
      cudaMemset(dSink, 0, static_cast<size_t>(hl) * sizeof(float));
      cudaMemset(dCos, 0, static_cast<size_t>(R + 256) * (rd / 2) * sizeof(float));
      cudaMemset(dSin, 0, static_cast<size_t>(R + 256) * (rd / 2) * sizeof(float));

      for (int i = 0; i < 3; ++i) {
        launch_dsv41_sparse_attn_prefill_sm120(
            reinterpret_cast<uint64_t>(dQ), reinterpret_cast<uint64_t>(dWsrc),
            reinterpret_cast<uint64_t>(dWlo), reinterpret_cast<uint64_t>(dCC),
            reinterpret_cast<uint64_t>(dCS), reinterpret_cast<uint64_t>(dIdx),
            reinterpret_cast<uint64_t>(dPos), reinterpret_cast<uint64_t>(dSink),
            reinterpret_cast<uint64_t>(dCos), reinterpret_cast<uint64_t>(dSin),
            reinterpret_cast<uint64_t>(dOut), scale, R, h_stride, wsrc_rows, n_idx, nullptr);
      }
      cudaDeviceSynchronize();
      constexpr int kIters = 10;
      cudaEventRecord(ev0, nullptr);
      for (int i = 0; i < kIters; ++i) {
        launch_dsv41_sparse_attn_prefill_sm120(
            reinterpret_cast<uint64_t>(dQ), reinterpret_cast<uint64_t>(dWsrc),
            reinterpret_cast<uint64_t>(dWlo), reinterpret_cast<uint64_t>(dCC),
            reinterpret_cast<uint64_t>(dCS), reinterpret_cast<uint64_t>(dIdx),
            reinterpret_cast<uint64_t>(dPos), reinterpret_cast<uint64_t>(dSink),
            reinterpret_cast<uint64_t>(dCos), reinterpret_cast<uint64_t>(dSin),
            reinterpret_cast<uint64_t>(dOut), scale, R, h_stride, wsrc_rows, n_idx, nullptr);
      }
      cudaEventRecord(ev1, nullptr);
      cudaEventSynchronize(ev1);
      float ms = 0.0f;
      cudaEventElapsedTime(&ms, ev0, ev1);
      ms /= static_cast<float>(kIters);
      std::printf(
          "[Cycle8 Microbench Native-SA R=%d n_idx=%d WIN=128] %.3f ms (%.1f tok/s single-layer)\n",
          R, n_idx, ms, (ms > 0.0f) ? (static_cast<double>(R) * 1000.0 / ms) : 0.0);
    }
    if (dQ) cudaFree(dQ);
    if (dWsrc) cudaFree(dWsrc);
    if (dWlo) cudaFree(dWlo);
    if (dCC) cudaFree(dCC);
    if (dCS) cudaFree(dCS);
    if (dIdx) cudaFree(dIdx);
    if (dPos) cudaFree(dPos);
    if (dSink) cudaFree(dSink);
    if (dCos) cudaFree(dCos);
    if (dSin) cudaFree(dSin);
    if (dOut) cudaFree(dOut);
  }

  cudaEventDestroy(ev0);
  cudaEventDestroy(ev1);
}

bool run_waveG18_hc_post_norm_and_f16_clamp_tests(std::mt19937& rng) {
  using namespace bf::dsv41;
  std::uniform_real_distribution<float> uf(-1.5f, 1.5f);
  std::uniform_real_distribution<float> up(0.1f, 1.2f);
  const float eps = 1e-6f;

  // (a) Fused launch_hc_post_and_rmsnorm_bf16 vs launch_hc_post_world + exact CPU RMSNorm
  struct HcCase {
    int rows;
    int d;
    int world;
  };
  const std::vector<HcCase> cases = {
      {1, 5120, 1},  {4, 5120, 1},  {8, 5120, 1},  {12, 5120, 1},
      {16, 5120, 1}, {32, 5120, 1}, {48, 5120, 1}, {8, 5120, 4},
      {4, 6144, 1},
  };

  for (const auto& tc : cases) {
    const size_t R = static_cast<size_t>(tc.rows);
    const size_t D = static_cast<size_t>(tc.d);
    const size_t W = static_cast<size_t>(tc.world);

    std::vector<float> hG(W * R * D);
    std::vector<__nv_bfloat16> hH(R * 4 * D);
    std::vector<float> hPost(R * 4);
    std::vector<float> hComb(R * 16);
    std::vector<float> hPre(R * 4);
    std::vector<__nv_bfloat16> hNormW(D);

    for (auto& v : hG) v = uf(rng);
    for (auto& v : hH) v = f2bf(uf(rng));
    for (auto& v : hPost) v = up(rng);
    for (auto& v : hComb) v = uf(rng) * 0.5f;
    for (auto& v : hPre) v = up(rng);
    for (auto& v : hNormW) v = f2bf(up(rng));

    void *dG = nullptr, *dH = nullptr, *dPost = nullptr, *dComb = nullptr;
    void *dPre = nullptr, *dNormW = nullptr;
    void *dHoutRef = nullptr, *dHoutFused = nullptr, *dOutFused = nullptr;
    cudaMalloc(&dG, hG.size() * sizeof(float));
    cudaMalloc(&dH, hH.size() * sizeof(__nv_bfloat16));
    cudaMalloc(&dPost, hPost.size() * sizeof(float));
    cudaMalloc(&dComb, hComb.size() * sizeof(float));
    cudaMalloc(&dPre, hPre.size() * sizeof(float));
    cudaMalloc(&dNormW, hNormW.size() * sizeof(__nv_bfloat16));
    cudaMalloc(&dHoutRef, R * 4 * D * sizeof(__nv_bfloat16));
    cudaMalloc(&dHoutFused, R * 4 * D * sizeof(__nv_bfloat16));
    cudaMalloc(&dOutFused, R * D * sizeof(__nv_bfloat16));

    cudaMemcpy(dG, hG.data(), hG.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dH, hH.data(), hH.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);
    cudaMemcpy(dPost, hPost.data(), hPost.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dComb, hComb.data(), hComb.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dPre, hPre.data(), hPre.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dNormW, hNormW.data(), hNormW.size() * sizeof(__nv_bfloat16),
               cudaMemcpyHostToDevice);
    cudaMemset(dHoutRef, 0, R * 4 * D * sizeof(__nv_bfloat16));
    cudaMemset(dHoutFused, 0, R * 4 * D * sizeof(__nv_bfloat16));
    cudaMemset(dOutFused, 0, R * D * sizeof(__nv_bfloat16));

    if (launch_hc_post_world(reinterpret_cast<uint64_t>(dG), reinterpret_cast<uint64_t>(dH),
                             reinterpret_cast<uint64_t>(dPost), reinterpret_cast<uint64_t>(dComb),
                             reinterpret_cast<uint64_t>(dHoutRef), W, R, D, nullptr) != 0) {
      std::fprintf(stderr, "FAIL: launch_hc_post_world failed (R=%zu D=%zu W=%zu)\n", R, D, W);
      return false;
    }
    if (launch_hc_post_and_rmsnorm_bf16(
            reinterpret_cast<uint64_t>(dG), reinterpret_cast<uint64_t>(dH),
            reinterpret_cast<uint64_t>(dPost), reinterpret_cast<uint64_t>(dComb),
            reinterpret_cast<uint64_t>(dHoutFused), reinterpret_cast<uint64_t>(dPre),
            reinterpret_cast<uint64_t>(dNormW), reinterpret_cast<uint64_t>(dOutFused), W, eps, R, D,
            nullptr) != 0) {
      std::fprintf(stderr, "FAIL: launch_hc_post_and_rmsnorm_bf16 failed (R=%zu D=%zu W=%zu)\n", R,
                   D, W);
      return false;
    }
    cudaDeviceSynchronize();

    std::vector<__nv_bfloat16> hHoutRef(R * 4 * D), hHoutFused(R * 4 * D), hOutFused(R * D);
    cudaMemcpy(hHoutRef.data(), dHoutRef, hHoutRef.size() * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(hHoutFused.data(), dHoutFused, hHoutFused.size() * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(hOutFused.data(), dOutFused, hOutFused.size() * 2, cudaMemcpyDeviceToHost);

    // 1. h_out must be 100% bit-exact vs launch_hc_post_world
    size_t h_diffs = 0;
    for (size_t i = 0; i < hHoutRef.size(); ++i) {
      uint16_t a = 0, b = 0;
      std::memcpy(&a, &hHoutRef[i], 2);
      std::memcpy(&b, &hHoutFused[i], 2);
      if (a != b) ++h_diffs;
    }
    if (h_diffs != 0) {
      std::fprintf(stderr, "FAIL: WaveG18 hc_post_and_rmsnorm h_out bit diffs=%zu (R=%zu D=%zu W=%zu)\n",
                   h_diffs, R, D, W);
      return false;
    }

    // 2. RMSNorm(sum_o pre_in[r,o] * bf16(h_out[r,o,:]), norm_w, eps) exact CPU reference
    std::vector<float> ref_bf_f(R * D), got_f(R * D);
    int max_ulp = 0;
    for (size_t r = 0; r < R; ++r) {
      std::vector<double> y(D, 0.0);
      double ss = 0.0;
      for (size_t j = 0; j < D; ++j) {
        double acc = 0.0;
        for (size_t o = 0; o < 4; ++o) {
          acc += static_cast<double>(hPre[r * 4 + o]) *
                 static_cast<double>(bf2f(hHoutRef[(r * 4 + o) * D + j]));
        }
        y[j] = acc;
        ss += acc * acc;
      }
      const double rinv = 1.0 / std::sqrt(ss / static_cast<double>(D) + static_cast<double>(eps));
      for (size_t j = 0; j < D; ++j) {
        const float r_val = static_cast<float>(y[j] * rinv * static_cast<double>(bf2f(hNormW[j])));
        const __nv_bfloat16 r_bf = f2bf(r_val);
        const __nv_bfloat16 g_bf = hOutFused[r * D + j];
        ref_bf_f[r * D + j] = bf2f(r_bf);
        got_f[r * D + j] = bf2f(g_bf);
        uint16_t ur = 0, ug = 0;
        std::memcpy(&ur, &r_bf, 2);
        std::memcpy(&ug, &g_bf, 2);
        if (ur != ug) {
          if ((ur ^ ug) & 0x8000u) {
            // Different signs only acceptable right at +-0
            if (std::fabs(ref_bf_f[r * D + j]) > 1e-6f || std::fabs(got_f[r * D + j]) > 1e-6f) {
              max_ulp = 999;
            }
          } else {
            const int d_ulp = std::abs(static_cast<int>(ur) - static_cast<int>(ug));
            if (d_ulp > max_ulp) max_ulp = d_ulp;
          }
        }
      }
    }
    float ma = 0.0f;
    const double db = sqnr_db(ref_bf_f, got_f, ma);
    std::printf(
        "[WaveG18 Fused HC-Post+RMSNorm] R=%2zu D=%zu W=%zu h_out_diffs=%zu SQNR=%.2f dB "
        "max_ulp=%d max_abs=%.6f\n",
        R, D, W, h_diffs, db, max_ulp, ma);
    if (!(db >= 60.0) || max_ulp > 1) {
      std::fprintf(stderr, "FAIL: WaveG18 hc_post_and_rmsnorm parity (SQNR=%.2f max_ulp=%d)\n", db,
                   max_ulp);
      return false;
    }

    // 3. CUDA Graph capture & dual replay bit-exact check at R=12, D=5120, W=1
    if (R == 12 && D == 5120 && W == 1) {
      cudaStream_t gstream = nullptr;
      cudaStreamCreateWithFlags(&gstream, cudaStreamNonBlocking);
      void *dHg = nullptr, *dOg = nullptr;
      cudaMalloc(&dHg, R * 4 * D * 2);
      cudaMalloc(&dOg, R * D * 2);
      cudaMemset(dHg, 0, R * 4 * D * 2);
      cudaMemset(dOg, 0, R * D * 2);

      cudaGraph_t graph = nullptr;
      cudaGraphExec_t exec = nullptr;
      if (cudaStreamBeginCapture(gstream, cudaStreamCaptureModeGlobal) != cudaSuccess ||
          launch_hc_post_and_rmsnorm_bf16(
              reinterpret_cast<uint64_t>(dG), reinterpret_cast<uint64_t>(dH),
              reinterpret_cast<uint64_t>(dPost), reinterpret_cast<uint64_t>(dComb),
              reinterpret_cast<uint64_t>(dHg), reinterpret_cast<uint64_t>(dPre),
              reinterpret_cast<uint64_t>(dNormW), reinterpret_cast<uint64_t>(dOg), W, eps, R, D,
              gstream) != 0 ||
          cudaStreamEndCapture(gstream, &graph) != cudaSuccess ||
          cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) != cudaSuccess) {
        std::fprintf(stderr, "FAIL: WaveG18 CUDA Graph capture failed\n");
        return false;
      }
      for (int rep = 0; rep < 2; ++rep) {
        cudaMemsetAsync(dHg, 0, R * 4 * D * 2, gstream);
        cudaMemsetAsync(dOg, 0, R * D * 2, gstream);
        cudaGraphLaunch(exec, gstream);
        cudaStreamSynchronize(gstream);
        std::vector<__nv_bfloat16> gH(R * 4 * D), gO(R * D);
        cudaMemcpy(gH.data(), dHg, gH.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(gO.data(), dOg, gO.size() * 2, cudaMemcpyDeviceToHost);
        if (std::memcmp(gH.data(), hHoutFused.data(), gH.size() * 2) != 0 ||
            std::memcmp(gO.data(), hOutFused.data(), gO.size() * 2) != 0) {
          std::fprintf(stderr, "FAIL: WaveG18 CUDA Graph replay %d not bit-exact\n", rep);
          return false;
        }
      }
      std::printf("[WaveG18 Fused HC-Post+RMSNorm CUDA-Graph] R=%zu D=%zu dual-replay bit-exact: PASS!\n",
                  R, D);
      cudaGraphExecDestroy(exec);
      cudaGraphDestroy(graph);
      cudaFree(dHg);
      cudaFree(dOg);
      cudaStreamDestroy(gstream);
    }

    cudaFree(dG);
    cudaFree(dH);
    cudaFree(dPost);
    cudaFree(dComb);
    cudaFree(dPre);
    cudaFree(dNormW);
    cudaFree(dHoutRef);
    cudaFree(dHoutFused);
    cudaFree(dOutFused);
  }

  // (b) Wave G18 BF16 -> FP16 outlier clamp test (launch_convert_bf16_to_f16)
  {
    const size_t N = 256;
    std::vector<__nv_bfloat16> hSrc(N);
    std::vector<float> hExp(N);
    const float special[16] = {
        0.0f,       1.5f,      -3.25f,     65504.0f, -65504.0f, 70000.0f,  -70000.0f,  1e5f,
        -1e5f,      1e10f,     -1e10f,     1e20f,    -1e20f,    1e35f,     -1e35f,     42.5f};
    for (size_t i = 0; i < N; ++i) {
      const float v = (i < 16) ? special[i] : uf(rng) * 100.0f;
      hSrc[i] = f2bf(v);
      const float bv = bf2f(hSrc[i]);
      hExp[i] = std::max(-65504.0f, std::min(65504.0f, bv));
    }
    void *dSrc = nullptr, *dDst = nullptr;
    cudaMalloc(&dSrc, N * sizeof(__nv_bfloat16));
    cudaMalloc(&dDst, N * sizeof(__half));
    cudaMemcpy(dSrc, hSrc.data(), N * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);
    cudaMemset(dDst, 0, N * sizeof(__half));
    if (launch_convert_bf16_to_f16(reinterpret_cast<uint64_t>(dSrc),
                                   reinterpret_cast<uint64_t>(dDst), N, nullptr) != 0) {
      std::fprintf(stderr, "FAIL: launch_convert_bf16_to_f16 failed\n");
      return false;
    }
    cudaDeviceSynchronize();
    std::vector<__half> hDst(N);
    cudaMemcpy(hDst.data(), dDst, N * sizeof(__half), cudaMemcpyDeviceToHost);
    size_t n_inf = 0, n_nan = 0, n_bad = 0;
    for (size_t i = 0; i < N; ++i) {
      const float g = __half2float(hDst[i]);
      if (std::isinf(g)) ++n_inf;
      if (std::isnan(g)) ++n_nan;
      const float e = hExp[i];
      if (std::fabs(e) >= 65504.0f) {
        if (g != e) ++n_bad;
      } else {
        const float tol = std::max(1e-3f, std::fabs(e) * 2e-3f);
        if (std::fabs(g - e) > tol) ++n_bad;
      }
    }
    cudaFree(dSrc);
    cudaFree(dDst);
    std::printf("[WaveG18 BF16->FP16 Clamp] N=%zu inf=%zu nan=%zu bad=%zu\n", N, n_inf, n_nan,
                n_bad);
    if (n_inf != 0 || n_nan != 0 || n_bad != 0) {
      std::fprintf(stderr, "FAIL: WaveG18 BF16->FP16 outlier clamp test failed\n");
      return false;
    }
  }
  return true;
}

int main(int argc, char** argv) {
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
  if (argc >= 2 && std::strcmp(argv[1], "--bench") == 0) {
    const int only_r = (argc >= 3) ? std::atoi(argv[2]) : 0;
    const int iters = (argc >= 4) ? std::atoi(argv[3]) : 5;
    return run_moe_bench(nk, only_r, iters);
  }
  if (!nk.reserve(64, 6, 16, 160, 512, err)) {
    std::fprintf(stderr, "reserve failed: %s\n", err.c_str());
    return 1;
  }

  // 0. Exact one-hot / power-of-2 lane-swizzle checks (max_abs < 1e-4)
  if (!run_moe_onehot_exact_test(nk)) return 2;

  // 1. Test FP8 32x32 UE8M0 linear (M = 1, 6, 32, 128)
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
    __nv_bfloat16* dWS;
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

    for (int M : {1, 6, 16, 24, 32, 128}) {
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
      std::printf("[FP8 32x32] M=%3d: SQNR=%.2f dB max_abs=%.6f\n", M, db, ma);
      // Cycle 3 lowers MXFP8 TC dispatch to M>=128 (~32.6 dB, matching test 3c's >=30.0 dB).
      const double min_db = (M >= 128) ? 30.0 : 48.0;
      if (db < min_db) return 2;
      if (M >= 128) {
        Dsv41NativeKernels::set_force_exact_moe(true);
        if (!nk.linear(nullptr, lin, reinterpret_cast<uint64_t>(dX), K,
                       reinterpret_cast<uint64_t>(dY), N, Exl3DType::F32, M,
                       reinterpret_cast<uint64_t>(dWS), nullptr, err)) {
          Dsv41NativeKernels::set_force_exact_moe(false);
          std::fprintf(stderr, "fp8 linear exact fallback failed: %s\n", err.c_str());
          return 1;
        }
        Dsv41NativeKernels::set_force_exact_moe(false);
        cudaDeviceSynchronize();
        cudaMemcpy(got.data(), dY, M * N * 4, cudaMemcpyDeviceToHost);
        float ma_ex = 0.0f;
        double db_ex = sqnr_db(ref, got, ma_ex);
        std::printf("[FP8 32x32 Exact] M=%3d: SQNR=%.2f dB max_abs=%.6f\n", M, db_ex, ma_ex);
        if (db_ex < 48.0) return 2;
      }
      cudaFree(dX);
      cudaFree(dY);
    }
    cudaFree(dW);
    cudaFree(dS);
    cudaFree(dWS);
  }

  // 1b. Test FP8 32x32 UE8M0 GEMV kM=16 with K=2560 > 2048 (exercises k_fp8_32x32_gemv_mr<16>)
  {
    const int N = 128, K = 2560;
    std::vector<uint8_t> hW(N * K), hS((N / 32) * (K / 32));
    for (auto& b : hW) {
      uint8_t v = static_cast<uint8_t>(u_e4(rng));
      if ((v & 0x7Fu) == 0x7Fu) v = 0;
      b = v;
    }
    for (auto& s : hS) s = static_cast<uint8_t>(u_sc(rng));
    uint8_t *dW, *dS;
    cudaMalloc(&dW, hW.size());
    cudaMalloc(&dS, hS.size());
    cudaMemcpy(dW, hW.data(), hW.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dS, hS.data(), hS.size(), cudaMemcpyHostToDevice);
    Dsv41Linear lin{};
    lin.words = reinterpret_cast<uint64_t>(dW);
    lin.scales = reinterpret_cast<uint64_t>(dS);
    lin.n = N;
    lin.k = K;
    lin.fmt = 1;
    for (int M : {16, 24, 32}) {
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
                     N, Exl3DType::F32, M, 0, nullptr, err)) {
        std::fprintf(stderr, "fp8 mr<16> linear failed: %s\n", err.c_str());
        return 1;
      }
      cudaDeviceSynchronize();
      std::vector<float> got(M * N);
      cudaMemcpy(got.data(), dY, M * N * 4, cudaMemcpyDeviceToHost);
      float ma = 0.0f;
      double db = sqnr_db(ref, got, ma);
      std::printf("[FP8 32x32 K=2560 mr16] M=%3d: SQNR=%.2f dB max_abs=%.6f\n", M, db, ma);
      if (db < 48.0) return 2;
      cudaFree(dX);
      cudaFree(dY);
    }
    cudaFree(dW);
    cudaFree(dS);
  }

  // 2. Test BF16 linear (M = 1, 6, 32, 128)
  {
    const int N = 256, K = 512;
    std::vector<__nv_bfloat16> hW(N * K);
    for (auto& v : hW) v = f2bf(uf(rng));

    __nv_bfloat16* dW;
    cudaMalloc(&dW, hW.size() * 2);
    cudaMemcpy(dW, hW.data(), hW.size() * 2, cudaMemcpyHostToDevice);

    Dsv41Linear lin{};
    lin.words = reinterpret_cast<uint64_t>(dW);
    lin.n = N;
    lin.k = K;
    lin.fmt = 2;

    for (int M : {1, 6, 16, 24, 32, 128}) {
      std::vector<__nv_bfloat16> hX(M * K);
      for (auto& v : hX) v = f2bf(uf(rng));
      std::vector<float> ref(M * N, 0.0f);
      for (int m = 0; m < M; ++m)
        for (int n = 0; n < N; ++n) {
          double acc = 0.0;
          for (int k = 0; k < K; ++k) {
            acc += static_cast<double>(bf2f(hX[m * K + k])) * static_cast<double>(bf2f(hW[n * K + k]));
          }
          ref[m * N + n] = static_cast<float>(acc);
        }

      __nv_bfloat16* dX;
      float* dY;
      cudaMalloc(&dX, hX.size() * 2);
      cudaMalloc(&dY, M * N * 4);
      cudaMemcpy(dX, hX.data(), hX.size() * 2, cudaMemcpyHostToDevice);

      if (!nk.linear(nullptr, lin, reinterpret_cast<uint64_t>(dX), K, reinterpret_cast<uint64_t>(dY),
                     N, Exl3DType::F32, M, 0, nullptr, err)) {
        std::fprintf(stderr, "bf16 linear failed: %s\n", err.c_str());
        return 1;
      }
      cudaDeviceSynchronize();
      std::vector<float> got(M * N);
      cudaMemcpy(got.data(), dY, M * N * 4, cudaMemcpyDeviceToHost);
      float ma = 0.0f;
      double db = sqnr_db(ref, got, ma);
      std::printf("[BF16     ] M=%3d: SQNR=%.2f dB max_abs=%.6f\n", M, db, ma);
      if (db < 55.0) return 2;
      cudaFree(dX);
      cudaFree(dY);
    }
    cudaFree(dW);
  }

  // 3a. MXFP4 Routed MoE + FP8 32x32 Shared Expert (R=1, 6, 16, 17, 32, 64 + CUDA Graph replay)
  if (!run_moe_case(nk, rng, /*E=*/8, /*H=*/512, /*W=*/128, /*top_k=*/2, {1, 6, 16, 17, 32, 64},
                    /*force_duplicates=*/true, "dup+tc")) {
    return 3;
  }

  // 3b. Non-64-multiple width (W=160) & top_k=6 (scratch_bf16 FP32 reuse path, DeepSeek-V4.1 k=6)
  if (!run_moe_case(nk, rng, /*E=*/12, /*H=*/320, /*W=*/160, /*top_k=*/6, {6, 40},
                    /*force_duplicates=*/true, "k6-oddW")) {
    return 3;
  }

  // 3c. SM121a MXFP8 32x32 GEMM (non-128-multiple N=576, strided ldy, BF16 & F32)
  {
    const int M = 256, N = 576, K = 512, ldy = 640;
    std::vector<uint8_t> hW(N * K), hS((N / 32) * (K / 32));
    std::uniform_int_distribution<int> u8(0, 255);
    std::uniform_int_distribution<int> us(123, 130);
    for (auto& b : hW) {
      int v = u8(rng);
      if ((v & 0x7F) == 0x7F) v = 0x38;
      b = static_cast<uint8_t>(v);
    }
    for (auto& s : hS) s = static_cast<uint8_t>(us(rng));

    std::vector<__nv_bfloat16> hX(M * K);
    for (auto& v : hX) v = f2bf(uf(rng));
    std::vector<float> ref(M * N, 0.0f);
    for (int m = 0; m < M; ++m) {
      for (int n = 0; n < N; ++n) {
        double acc = 0.0;
        for (int k = 0; k < K; ++k) {
          float wv = host_e4m3(hW[n * K + k]) * host_ue8m0(hS[(n / 32) * (K / 32) + (k / 32)]);
          acc += static_cast<double>(bf2f(hX[m * K + k])) * static_cast<double>(wv);
        }
        ref[m * N + n] = static_cast<float>(acc);
      }
    }

    uint8_t *dW, *dS;
    __nv_bfloat16 *dX, *dYbf, *dWS;
    float* dYf;
    cudaMalloc(&dW, hW.size()); cudaMalloc(&dS, hS.size());
    cudaMalloc(&dX, hX.size() * 2); cudaMalloc(&dYbf, M * ldy * 2);
    cudaMalloc(&dYf, M * ldy * 4); cudaMalloc(&dWS, N * K * 2);
    cudaMemcpy(dW, hW.data(), hW.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dS, hS.data(), hS.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dX, hX.data(), hX.size() * 2, cudaMemcpyHostToDevice);

    Dsv41Linear lin{};
    lin.words = reinterpret_cast<uint64_t>(dW);
    lin.scales = reinterpret_cast<uint64_t>(dS);
    lin.n = N; lin.k = K; lin.fmt = 1;

    if (!nk.linear(nullptr, lin, reinterpret_cast<uint64_t>(dX), K, reinterpret_cast<uint64_t>(dYbf),
                   ldy, Exl3DType::BF16, M, reinterpret_cast<uint64_t>(dWS), nullptr, err)) {
      std::fprintf(stderr, "mxfp8 linear BF16 failed: %s\n", err.c_str());
      return 1;
    }
    if (!nk.linear(nullptr, lin, reinterpret_cast<uint64_t>(dX), K, reinterpret_cast<uint64_t>(dYf),
                   ldy, Exl3DType::F32, M, reinterpret_cast<uint64_t>(dWS), nullptr, err)) {
      std::fprintf(stderr, "mxfp8 linear F32 failed: %s\n", err.c_str());
      return 1;
    }
    cudaDeviceSynchronize();
    std::vector<__nv_bfloat16> got_bf(M * ldy);
    std::vector<float> got_f(M * ldy), got_bf_pack(M * N), got_f_pack(M * N);
    cudaMemcpy(got_bf.data(), dYbf, got_bf.size() * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(got_f.data(), dYf, got_f.size() * 4, cudaMemcpyDeviceToHost);
    for (int m = 0; m < M; ++m)
      for (int n = 0; n < N; ++n) {
        got_bf_pack[m * N + n] = bf2f(got_bf[m * ldy + n]);
        got_f_pack[m * N + n] = got_f[m * ldy + n];
      }
    float ma1 = 0.0f, ma2 = 0.0f;
    double db1 = sqnr_db(ref, got_bf_pack, ma1);
    double db2 = sqnr_db(ref, got_f_pack, ma2);
    std::printf("[MXFP8 32x32 N=576] BF16 SQNR=%.2f dB | F32 SQNR=%.2f dB\n", db1, db2);
    if (db1 < 30.0 || db2 < 30.0) return 2;
    cudaFree(dW); cudaFree(dS); cudaFree(dX); cudaFree(dYbf); cudaFree(dYf); cudaFree(dWS);
  }

  // 3d. FP8 1x32 UE8M0 lm_head (quantize_bf16_to_fp8_1x32 + fmt==3 GEMV & cuBLAS)
  {
    const int N = 384, K = 512;
    std::vector<__nv_bfloat16> hW(N * K);
    for (auto& v : hW) v = f2bf(uf(rng));
    __nv_bfloat16* dWbf;
    uint8_t *dW8, *dS8;
    __nv_bfloat16* dWS;
    cudaMalloc(&dWbf, hW.size() * 2);
    cudaMalloc(&dW8, N * K);
    cudaMalloc(&dS8, N * (K / 32));
    cudaMalloc(&dWS, N * K * 2);
    cudaMemcpy(dWbf, hW.data(), hW.size() * 2, cudaMemcpyHostToDevice);
    if (!Dsv41NativeKernels::quantize_bf16_to_fp8_1x32(
            nullptr, reinterpret_cast<uint64_t>(dWbf), reinterpret_cast<uint64_t>(dW8),
            reinterpret_cast<uint64_t>(dS8), N, K, err)) {
      std::fprintf(stderr, "quantize_bf16_to_fp8_1x32 failed: %s\n", err.c_str());
      return 1;
    }
    Dsv41Linear lin{};
    lin.words = reinterpret_cast<uint64_t>(dW8);
    lin.scales = reinterpret_cast<uint64_t>(dS8);
    lin.n = N; lin.k = K; lin.fmt = 3;
    for (int M : {1, 5, 16}) {
      std::vector<__nv_bfloat16> hX(M * K);
      for (auto& v : hX) v = f2bf(uf(rng));
      std::vector<float> ref(M * N, 0.0f);
      for (int m = 0; m < M; ++m)
        for (int n = 0; n < N; ++n) {
          double acc = 0.0;
          for (int k = 0; k < K; ++k) acc += double(bf2f(hX[m * K + k])) * double(bf2f(hW[n * K + k]));
          ref[m * N + n] = static_cast<float>(acc);
        }
      __nv_bfloat16* dX;
      float* dY;
      cudaMalloc(&dX, hX.size() * 2);
      cudaMalloc(&dY, M * N * 4);
      cudaMemcpy(dX, hX.data(), hX.size() * 2, cudaMemcpyHostToDevice);
      if (!nk.linear(nullptr, lin, reinterpret_cast<uint64_t>(dX), K, reinterpret_cast<uint64_t>(dY),
                     N, Exl3DType::F32, M, reinterpret_cast<uint64_t>(dWS), nullptr, err)) {
        std::fprintf(stderr, "fp8 1x32 linear failed: %s\n", err.c_str());
        return 1;
      }
      cudaDeviceSynchronize();
      std::vector<float> got(M * N);
      cudaMemcpy(got.data(), dY, M * N * 4, cudaMemcpyDeviceToHost);
      float ma = 0.0f;
      double db = sqnr_db(ref, got, ma);
      std::printf("[FP8 1x32 ] M=%3d: SQNR=%.2f dB max_abs=%.6f\n", M, db, ma);
      const double min_db = (M >= 13 && M <= 64) ? 28.0 : 32.0;
      if (db < min_db) return 2;
      cudaFree(dX); cudaFree(dY);
    }
    cudaFree(dWbf); cudaFree(dW8); cudaFree(dS8); cudaFree(dWS);
  }

  // 3e. Fused W4A4 prefill MoE (R=197, E=2, top_k=2 -> 197 tok/expert: full 128 tile + ODD 69 partial tile exercising wm=0, wm=1 & divergent sub8 warp shuffles)
  {
    const int E = 2, H = 512, W = 128, top_k = 2, R = 197;
    const int slots = top_k + 1;
    std::vector<uint8_t> hW1(E * W * (H / 2)), hS1(E * W * (H / 32));
    std::vector<uint8_t> hW3(E * W * (H / 2)), hS3(E * W * (H / 32));
    std::vector<uint8_t> hW2(E * H * (W / 2)), hS2(E * H * (W / 32));
    std::uniform_int_distribution<int> u8(0, 255), us(124, 129);
    for (auto& b : hW1) b = static_cast<uint8_t>(u8(rng));
    for (auto& b : hW3) b = static_cast<uint8_t>(u8(rng));
    for (auto& b : hW2) b = static_cast<uint8_t>(u8(rng));
    for (auto& s : hS1) s = static_cast<uint8_t>(us(rng));
    for (auto& s : hS3) s = static_cast<uint8_t>(us(rng));
    for (auto& s : hS2) s = static_cast<uint8_t>(us(rng));
    std::vector<__nv_bfloat16> hX(R * H);
    for (auto& v : hX) v = f2bf(uf(rng));
    std::vector<int32_t> hPick(R * slots, 0);
    std::vector<float> hWts(R * slots, 0.5f);
    for (int r = 0; r < R; ++r) {
      hPick[r * slots + 0] = r % E;
      hPick[r * slots + 1] = (r + 1) % E;
      hPick[r * slots + 2] = E;
      hWts[r * slots + 0] = 0.6f;
      hWts[r * slots + 1] = 0.4f;
      hWts[r * slots + 2] = 1.0f;
    }
    std::vector<float> ref(R * H, 0.0f);
    for (int r = 0; r < R; ++r) {
      for (int s = 0; s < top_k; ++s) {
        int e = hPick[r * slots + s];
        float wt = hWts[r * slots + s];
        std::vector<float> act(W, 0.0f);
        for (int j = 0; j < W; ++j) {
          double g = 0.0, u = 0.0;
          for (int k = 0; k < H; ++k) {
            float x = bf2f(hX[r * H + k]);
            uint8_t b1 = hW1[(e * W + j) * (H / 2) + (k >> 1)];
            uint8_t b3 = hW3[(e * W + j) * (H / 2) + (k >> 1)];
            float w1 = host_e2m1((k & 1) ? (b1 >> 4) : (b1 & 15)) * host_ue8m0(hS1[(e * W + j) * (H / 32) + (k >> 5)]);
            float w3 = host_e2m1((k & 1) ? (b3 >> 4) : (b3 & 15)) * host_ue8m0(hS3[(e * W + j) * (H / 32) + (k >> 5)]);
            g += x * w1; u += x * w3;
          }
          float gf = static_cast<float>(g), uf_v = static_cast<float>(u);
          act[j] = (gf / (1.0f + std::exp(-gf))) * uf_v * wt;
        }
        for (int h = 0; h < H; ++h) {
          double acc = 0.0;
          for (int j = 0; j < W; ++j) {
            uint8_t b2 = hW2[(e * H + h) * (W / 2) + (j >> 1)];
            float w2 = host_e2m1((j & 1) ? (b2 >> 4) : (b2 & 15)) * host_ue8m0(hS2[(e * H + h) * (W / 32) + (j >> 5)]);
            acc += act[j] * w2;
          }
          ref[r * H + h] += static_cast<float>(acc);
        }
      }
    }
    uint8_t *dW1, *dS1, *dW3, *dS3, *dW2, *dS2;
    __nv_bfloat16 *dX, *dScr;
    int32_t* dPick; float *dWts, *dOut;
    cudaMalloc(&dW1, hW1.size()); cudaMalloc(&dS1, hS1.size());
    cudaMalloc(&dW3, hW3.size()); cudaMalloc(&dS3, hS3.size());
    cudaMalloc(&dW2, hW2.size()); cudaMalloc(&dS2, hS2.size());
    cudaMalloc(&dX, hX.size() * 2); cudaMalloc(&dScr, R * slots * W * 2);
    cudaMalloc(&dPick, hPick.size() * 4); cudaMalloc(&dWts, hWts.size() * 4);
    cudaMalloc(&dOut, R * H * 4);
    cudaMemcpy(dW1, hW1.data(), hW1.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dS1, hS1.data(), hS1.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dW3, hW3.data(), hW3.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dS3, hS3.data(), hS3.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dW2, hW2.data(), hW2.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dS2, hS2.data(), hS2.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dX, hX.data(), hX.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dPick, hPick.data(), hPick.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dWts, hWts.data(), hWts.size() * 4, cudaMemcpyHostToDevice);
    Dsv41Experts ex{};
    ex.is_native = true; ex.count = E + 1; ex.dims = H; ex.width = W;
    ex.mxfp4_w1 = reinterpret_cast<uint64_t>(dW1); ex.mxfp4_s1 = reinterpret_cast<uint64_t>(dS1);
    ex.mxfp4_w3 = reinterpret_cast<uint64_t>(dW3); ex.mxfp4_s3 = reinterpret_cast<uint64_t>(dS3);
    ex.mxfp4_w2 = reinterpret_cast<uint64_t>(dW2); ex.mxfp4_s2 = reinterpret_cast<uint64_t>(dS2);
    if (!nk.experts(nullptr, ex, reinterpret_cast<uint64_t>(dX), H, reinterpret_cast<uint64_t>(dPick),
                    reinterpret_cast<uint64_t>(dWts), reinterpret_cast<uint64_t>(dOut),
                    reinterpret_cast<uint64_t>(dScr), R, slots, 0.0f, err, 0)) {
      std::fprintf(stderr, "w4a8/w4a4 fused moe failed: %s\n", err.c_str());
      return 3;
    }
    cudaDeviceSynchronize();
    std::vector<float> got(R * H);
    cudaMemcpy(got.data(), dOut, got.size() * 4, cudaMemcpyDeviceToHost);
    float ma = 0.0f;
    double db = sqnr_db(ref, got, ma);
    const char* w4a8_env = std::getenv("BLACKFOLD_DSV41_W4A8");
    const bool w4a8_on = !w4a8_env || w4a8_env[0] != '0';
    std::printf("[%s Fused MoE R=%d] SQNR=%.2f dB max_abs=%.6f\n",
                w4a8_on ? "W4A8" : "W4A4", R, db, ma);
    const double min_db = w4a8_on ? 26.0 : 14.0;
    if (db < min_db) {
      std::fprintf(stderr, "FAIL: %s MoE SQNR %.2f < %.1f dB\n",
                   w4a8_on ? "W4A8" : "W4A4", db, min_db);
      return 3;
    }

    // Verify exact TC fallback via set_force_exact_moe(true)
    Dsv41NativeKernels::set_force_exact_moe(true);
    if (!nk.experts(nullptr, ex, reinterpret_cast<uint64_t>(dX), H, reinterpret_cast<uint64_t>(dPick),
                    reinterpret_cast<uint64_t>(dWts), reinterpret_cast<uint64_t>(dOut),
                    reinterpret_cast<uint64_t>(dScr), R, slots, 0.0f, err, 0)) {
      std::fprintf(stderr, "exact TC fallback moe failed: %s\n", err.c_str());
      Dsv41NativeKernels::set_force_exact_moe(false);
      return 3;
    }
    Dsv41NativeKernels::set_force_exact_moe(false);
    cudaDeviceSynchronize();
    cudaMemcpy(got.data(), dOut, got.size() * 4, cudaMemcpyDeviceToHost);
    double db_exact = sqnr_db(ref, got, ma);
    std::printf("[Exact TC Fallback R=%d] SQNR=%.2f dB max_abs=%.6f\n", R, db_exact, ma);
    if (db_exact < 50.0) {
      std::fprintf(stderr, "FAIL: exact TC fallback SQNR %.2f < 50.0 dB\n", db_exact);
      return 3;
    }

    cudaFree(dW1); cudaFree(dS1); cudaFree(dW3); cudaFree(dS3); cudaFree(dW2); cudaFree(dS2);
    cudaFree(dX); cudaFree(dScr); cudaFree(dPick); cudaFree(dWts); cudaFree(dOut);
  }

  // 3f. W4A8 MoE with non-128-multiple H=192, shared FP8 expert, R=256 (tests zero-memset,
  //     mxfp8_x_q8 reuse across routed+shared, BN=128 tail cols, and invalid pick=-1 safety)
  {
    const int E = 4, H = 192, W = 128, top_k = 6, R = 256;
    const int slots = top_k + 1;
    const float limit = 10.0f;
    std::vector<uint8_t> hW1(E * W * (H / 2)), hS1(E * W * (H / 32));
    std::vector<uint8_t> hW3(E * W * (H / 2)), hS3(E * W * (H / 32));
    std::vector<uint8_t> hW2(E * H * (W / 2)), hS2(E * H * (W / 32));
    std::vector<uint8_t> hSh1(W * H), hShS1((W / 32) * (H / 32));
    std::vector<uint8_t> hSh3(W * H), hShS3((W / 32) * (H / 32));
    std::vector<uint8_t> hSh2(H * W), hShS2((H / 32) * (W / 32));
    std::uniform_int_distribution<int> u8(0, 255), us(124, 128), us_fp8(118, 122);
    for (auto* v : {&hW1, &hW3, &hW2})
      for (auto& b : *v) b = static_cast<uint8_t>(u8(rng));
    for (auto* v : {&hS1, &hS3, &hS2})
      for (auto& b : *v) b = static_cast<uint8_t>(us(rng));
    for (auto* v : {&hShS1, &hShS3, &hShS2})
      for (auto& b : *v) b = static_cast<uint8_t>(us_fp8(rng));
    for (auto* v : {&hSh1, &hSh3, &hSh2})
      for (auto& b : *v) {
        uint8_t x = static_cast<uint8_t>(u8(rng));
        if ((x & 0x7Fu) == 0x7Fu) x = 0x38;
        b = x;
      }

    std::vector<__nv_bfloat16> hX(R * H);
    for (auto& v : hX) v = f2bf(uf(rng) * 0.5f);
    std::vector<int32_t> hPick(R * slots);
    std::vector<float> hWts(R * slots);
    for (int r = 0; r < R; ++r) {
      for (int s = 0; s < top_k; ++s) {
        // Inject invalid pick=-1 on r==5, s==2 to verify reducer mask without memsetting w2_pair
        hPick[r * slots + s] = (r == 5 && s == 2) ? -1 : ((r + s) % E);
        hWts[r * slots + s] = 0.25f + 0.05f * static_cast<float>(s);
      }
      hPick[r * slots + top_k] = E;
      hWts[r * slots + top_k] = 1.0f;
    }

    std::vector<float> ref(R * H, 0.0f);
    for (int r = 0; r < R; ++r) {
      std::vector<float> xr(H);
      for (int k = 0; k < H; ++k) xr[k] = bf2f(hX[r * H + k]);
      for (int s = 0; s < top_k; ++s) {
        int e = hPick[r * slots + s];
        if (e < 0 || e >= E) continue;
        float wt = hWts[r * slots + s];
        std::vector<float> act(W, 0.0f);
        for (int j = 0; j < W; ++j) {
          double g = 0.0, u = 0.0;
          for (int k = 0; k < H; ++k) {
            uint8_t b1 = hW1[(e * W + j) * (H / 2) + (k >> 1)];
            uint8_t b3 = hW3[(e * W + j) * (H / 2) + (k >> 1)];
            float w1 = host_e2m1((k & 1) ? (b1 >> 4) : (b1 & 15)) *
                       host_ue8m0(hS1[(e * W + j) * (H / 32) + (k >> 5)]);
            float w3 = host_e2m1((k & 1) ? (b3 >> 4) : (b3 & 15)) *
                       host_ue8m0(hS3[(e * W + j) * (H / 32) + (k >> 5)]);
            g += xr[k] * w1;
            u += xr[k] * w3;
          }
          float gc = std::min(static_cast<float>(g), limit);
          float uc = std::clamp(static_cast<float>(u), -limit, limit);
          act[j] = (gc / (1.0f + std::exp(-gc))) * uc * wt;
        }
        for (int h = 0; h < H; ++h) {
          double acc = 0.0;
          for (int j = 0; j < W; ++j) {
            uint8_t b2 = hW2[(e * H + h) * (W / 2) + (j >> 1)];
            float w2 = host_e2m1((j & 1) ? (b2 >> 4) : (b2 & 15)) *
                       host_ue8m0(hS2[(e * H + h) * (W / 32) + (j >> 5)]);
            acc += act[j] * w2;
          }
          ref[r * H + h] += static_cast<float>(acc);
        }
      }
      // Shared FP8 32x32 expert
      std::vector<float> sact(W);
      for (int j = 0; j < W; ++j) {
        double g = 0.0, u = 0.0;
        for (int k = 0; k < H; ++k) {
          g += static_cast<double>(host_e4m3(hSh1[j * H + k]) *
                                   host_ue8m0(hShS1[(j / 32) * (H / 32) + (k / 32)])) * xr[k];
          u += static_cast<double>(host_e4m3(hSh3[j * H + k]) *
                                   host_ue8m0(hShS3[(j / 32) * (H / 32) + (k / 32)])) * xr[k];
        }
        float gc = std::min(static_cast<float>(g), limit);
        float uc = std::clamp(static_cast<float>(u), -limit, limit);
        sact[j] = (gc / (1.0f + std::exp(-gc))) * uc;
      }
      for (int h = 0; h < H; ++h) {
        double acc = 0.0;
        for (int j = 0; j < W; ++j)
          acc += static_cast<double>(host_e4m3(hSh2[h * W + j]) *
                                     host_ue8m0(hShS2[(h / 32) * (W / 32) + (j / 32)])) * sact[j];
        ref[r * H + h] += static_cast<float>(acc);
      }
    }

    std::vector<void*> dev_a;
    auto up8 = [&](const std::vector<uint8_t>& v) -> uint64_t {
      void* p = nullptr;
      cudaMalloc(&p, v.size());
      cudaMemcpy(p, v.data(), v.size(), cudaMemcpyHostToDevice);
      dev_a.push_back(p);
      return reinterpret_cast<uint64_t>(p);
    };
    Dsv41Experts ex{};
    ex.is_native = true; ex.count = E + 1; ex.dims = H; ex.width = W;
    ex.mxfp4_w1 = up8(hW1); ex.mxfp4_s1 = up8(hS1);
    ex.mxfp4_w3 = up8(hW3); ex.mxfp4_s3 = up8(hS3);
    ex.mxfp4_w2 = up8(hW2); ex.mxfp4_s2 = up8(hS2);
    ex.sh_w1 = {up8(hSh1), up8(hShS1), 0, 0, uint32_t(H), uint32_t(W), 0, 0, 1};
    ex.sh_w3 = {up8(hSh3), up8(hShS3), 0, 0, uint32_t(H), uint32_t(W), 0, 0, 1};
    ex.sh_w2 = {up8(hSh2), up8(hShS2), 0, 0, uint32_t(W), uint32_t(H), 0, 0, 1};

    void *dX, *dPick, *dWts, *dOut, *dScr, *dWS;
    cudaMalloc(&dX, hX.size() * 2);
    cudaMalloc(&dPick, hPick.size() * 4);
    cudaMalloc(&dWts, hWts.size() * 4);
    cudaMalloc(&dOut, R * H * 4);
    cudaMalloc(&dScr, R * slots * W * 2);
    cudaMalloc(&dWS, W * H * 2);
    cudaMemcpy(dX, hX.data(), hX.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dPick, hPick.data(), hPick.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dWts, hWts.data(), hWts.size() * 4, cudaMemcpyHostToDevice);
    // Poison dOut with non-zero garbage to verify zero-memset overwrite!
    cudaMemset(dOut, 0x42, R * H * 4);

    if (!nk.experts(nullptr, ex, reinterpret_cast<uint64_t>(dX), H, reinterpret_cast<uint64_t>(dPick),
                    reinterpret_cast<uint64_t>(dWts), reinterpret_cast<uint64_t>(dOut),
                    reinterpret_cast<uint64_t>(dScr), R, slots, limit, err,
                    reinterpret_cast<uint64_t>(dWS))) {
      std::fprintf(stderr, "w4a8+shared H=192 R=256 failed: %s\n", err.c_str());
      return 3;
    }
    cudaDeviceSynchronize();
    std::vector<float> got(R * H);
    cudaMemcpy(got.data(), dOut, got.size() * 4, cudaMemcpyDeviceToHost);
    float ma = 0.0f;
    double db = sqnr_db(ref, got, ma);
    const char* pf_w4a4_env = std::getenv("BLACKFOLD_DSV41_PREFILL_W4A4");
    const bool pf_w4a4_on = !pf_w4a4_env || pf_w4a4_env[0] != '0';
    const char* w4a8_env = std::getenv("BLACKFOLD_DSV41_W4A8");
    const bool w4a8_on = !w4a8_env || w4a8_env[0] != '0';
    const double cos_v = cosine_sim(ref, got);
    std::printf("[%s + Shared FP8 H=192 R=256] SQNR=%.2f dB cos=%.5f max_abs=%.6f\n",
                pf_w4a4_on ? "W4A4" : (w4a8_on ? "W4A8" : "TC"), db, cos_v, ma);
    const double min_db = pf_w4a4_on ? 13.0 : (w4a8_on ? 26.0 : 40.0);
    if (db < min_db || cos_v < 0.97) {
      std::fprintf(stderr, "FAIL: %s+Shared SQNR %.2f < %.1f dB or cos %.5f < 0.97\n",
                   pf_w4a4_on ? "W4A4" : "W4A8", db, min_db, cos_v);
      return 3;
    }
    cudaFree(dX); cudaFree(dPick); cudaFree(dWts); cudaFree(dOut); cudaFree(dScr); cudaFree(dWS);
    for (void* p : dev_a) cudaFree(p);
  }

  // 3g. W4A8 L2-banded direct-W2 vs pair+reduce accuracy + multi-band + R=256 timing
  if (!run_w4a8_direct_band_tests(nk, rng)) return 3;

  // 4. Host dsv41_rope_extrapolate_check tests
  if (!run_rope_extrapolate_tests()) return 5;

  // 5. Test WORLD=4 hc_post_world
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

  // 6. Test launch_row_target_logprob_f32 (strided ld, extreme logit shifts, out-of-range targets)
  {
    const size_t rows = 6;
    const size_t vocab = 4099;
    const size_t ld = 4128;
    std::vector<float> hLogits(rows * ld, 0.0f);
    std::vector<int32_t> hTargets = {0, 137, static_cast<int32_t>(vocab - 1), 2048, -1,
                                     static_cast<int32_t>(vocab)};
    std::vector<float> ref(rows, 0.0f);
    for (size_t r = 0; r < rows; ++r) {
      const float shift = (r == 1) ? 85.0f : ((r == 2) ? -90.0f : 0.0f);
      float max_v = -1e38f;
      for (size_t j = 0; j < vocab; ++j) {
        const float v = uf(rng) * 8.0f + shift;
        hLogits[r * ld + j] = v;
        if (v > max_v) max_v = v;
      }
      double sum_exp = 0.0;
      for (size_t j = 0; j < vocab; ++j) {
        sum_exp += std::exp(static_cast<double>(hLogits[r * ld + j] - max_v));
      }
      const int32_t t = hTargets[r];
      ref[r] = (t >= 0 && t < static_cast<int32_t>(vocab))
                   ? static_cast<float>(static_cast<double>(hLogits[r * ld + t]) -
                                        (static_cast<double>(max_v) + std::log(sum_exp)))
                   : -100.0f;
    }

    float *dL = nullptr, *dOut = nullptr;
    int32_t* dT = nullptr;
    cudaMalloc(&dL, hLogits.size() * sizeof(float));
    cudaMalloc(&dT, hTargets.size() * sizeof(int32_t));
    cudaMalloc(&dOut, rows * sizeof(float));
    cudaMemcpy(dL, hLogits.data(), hLogits.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dT, hTargets.data(), hTargets.size() * sizeof(int32_t), cudaMemcpyHostToDevice);

    if (launch_row_target_logprob_f32(reinterpret_cast<uint64_t>(dL), ld, vocab,
                                      reinterpret_cast<uint64_t>(dT),
                                      reinterpret_cast<uint64_t>(dOut), rows, nullptr) != 0) {
      std::fprintf(stderr, "FAIL: launch_row_target_logprob_f32 returned error\n");
      return 6;
    }
    cudaDeviceSynchronize();
    std::vector<float> got(rows, 0.0f);
    cudaMemcpy(got.data(), dOut, rows * sizeof(float), cudaMemcpyDeviceToHost);
    float max_err = 0.0f;
    for (size_t r = 0; r < rows; ++r) {
      max_err = std::max(max_err, std::fabs(got[r] - ref[r]));
    }
    std::printf("[row_target_logprob_f32] rows=%zu vocab=%zu max_abs=%.2e\n", rows, vocab,
                max_err);
    cudaFree(dL);
    cudaFree(dT);
    cudaFree(dOut);
    if (max_err > 1e-5f) {
      std::fprintf(stderr, "FAIL: row_target_logprob_f32 max_abs=%.2e > 1e-5\n", max_err);
      return 6;
    }
  }

  // 7. Cycle 2 tests: 4.5-bpw FP16-scale MXFP4 decode dense (linear + shared expert) & OEA prune
  if (!run_decode_dense_fp4_linear_test(nk, rng)) return 7;
  if (!run_decode_dense_fp4_shared_expert_test(nk, rng)) return 8;
  if (!run_oea_prune_pick_tests(nk, rng)) return 9;

  // 8. Cycle 3/4/5 tests: 4.25-bpw H_32 MXFP4 prefill dense GEMM (ldmatrix) & W4A4 MoE
  if (!run_prefill_dense_h32_mxfp4_linear_test(nk, rng)) return 10;
  if (!run_prefill_w4a4_moe_and_h32_shared_test(nk, rng)) return 11;

  // 9. Cycle 6 tests: BF16 MoE output + BF16-accum shared expert + BF16 posted HC kernels
  if (!run_cycle6_bf16_moe_and_hc_tests(nk, rng)) return 12;

  // 10. Cycle 7 tests: L2-resident W2-direct BF16 MoE + Native 8-Warp Split-D Sparse Attn Prefill
  if (!run_cycle7_w2_direct_and_sparse_attn_tests(nk, rng)) return 13;

  // 10b. Wave 1 tests: W4A16 TC batched dense/shared + BM=16 batched TC MoE + CUDA Graph dual replay
  if (!run_wave1_batched_decode_tc_tests(nk, rng)) return 14;

  // 10c. Wave 2A tests: Vec4+Dual H32 quant + Fused Shared W13+SwiGLU+H32 + L2 M-Grouping
  if (!run_wave2a_prefill_moe_and_h32_tests(nk, rng)) return 15;

  // 10d. Wave 2B tests: Fused HC-Pre H32+Raw Quant (bit-exact) + M_q=4 Sliding-Window SA
  if (!run_wave2b_hc_quant_and_sa_mq4_tests(nk, rng)) return 16;

  // 10e. Wave A tests: 6-pass 11-bit radix topk_indices & topk_i64 (vis cap, ties, NaN, n_eff<=k)
  {
    using namespace bf::dsv41;
    const int rows = 16;
    const int n = 8192;
    const int k = 512;
    std::vector<float> hScore(rows * n);
    std::vector<int64_t> hVis = {0, 1, 17, 511, 512, 513, 1024, 2048,
                                 4095, 4096, 6000, 8191, 8192, 9999, 8192, 8192};
    for (int r = 0; r < rows; ++r) {
      for (int j = 0; j < n; ++j) {
        if (r == 14) {
          // Heavy tie stress test (only 4 distinct values including -0.0f / +0.0f)
          const int mod = (j * 7 + r) & 3;
          hScore[r * n + j] = (mod == 0) ? 1.5f : ((mod == 1) ? -0.0f : ((mod == 2) ? 0.0f : -2.0f));
        } else if (r == 15) {
          // NaN quarantine + extreme negatives
          hScore[r * n + j] = ((j % 5) == 0) ? std::numeric_limits<float>::quiet_NaN()
                                             : (uf(rng) * 100.0f);
        } else {
          hScore[r * n + j] = uf(rng) * 20.0f;
        }
      }
    }
    auto host_score_key = [](float x, int j) -> uint64_t {
      if (std::isnan(x)) x = -std::numeric_limits<float>::infinity();
      uint32_t bits = 0;
      std::memcpy(&bits, &x, 4);
      if (bits == 0x80000000u) bits = 0u;
      const int32_t sb = static_cast<int32_t>(bits);
      const int32_t ord = (sb < 0) ? (sb ^ 0x7FFFFFFF) : sb;
      const uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(ord)) << 32) |
                           static_cast<uint64_t>(0xFFFFFFFFu - static_cast<uint32_t>(j));
      return key ^ 0x8000000000000000ull;
    };

    float* dScore = nullptr;
    int64_t *dVis = nullptr, *dOut = nullptr;
    cudaMalloc(&dScore, hScore.size() * sizeof(float));
    cudaMalloc(&dVis, hVis.size() * sizeof(int64_t));
    cudaMalloc(&dOut, static_cast<size_t>(rows) * k * sizeof(int64_t));
    cudaMemcpy(dScore, hScore.data(), hScore.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dVis, hVis.data(), hVis.size() * sizeof(int64_t), cudaMemcpyHostToDevice);

    if (launch_topk_indices(reinterpret_cast<uint64_t>(dScore), n, rows, n, k,
                            reinterpret_cast<uint64_t>(dVis), reinterpret_cast<uint64_t>(dOut),
                            nullptr) != 0) {
      std::fprintf(stderr, "FAIL: launch_topk_indices returned error\n");
      return 17;
    }
    cudaDeviceSynchronize();
    std::vector<int64_t> got(rows * k);
    cudaMemcpy(got.data(), dOut, got.size() * sizeof(int64_t), cudaMemcpyDeviceToHost);

    for (int r = 0; r < rows; ++r) {
      const int n_eff = std::max<int>(0, static_cast<int>(std::min<int64_t>(hVis[r], n)));
      std::vector<int64_t> ref(k, -1);
      if (n_eff <= k) {
        for (int j = 0; j < n_eff; ++j) ref[j] = j;
      } else {
        std::vector<std::pair<uint64_t, int>> items(n_eff);
        for (int j = 0; j < n_eff; ++j) items[j] = {host_score_key(hScore[r * n + j], j), j};
        std::nth_element(items.begin(), items.begin() + k, items.end(),
                         [](const auto& a, const auto& b) { return a.first > b.first; });
        items.resize(k);
        std::sort(items.begin(), items.end(),
                  [](const auto& a, const auto& b) { return a.second < b.second; });
        for (int i = 0; i < k; ++i) ref[i] = items[i].second;
      }
      for (int i = 0; i < k; ++i) {
        if (got[r * k + i] != ref[i]) {
          std::fprintf(stderr,
                       "FAIL: topk_indices mismatch r=%d (vis=%lld) i=%d got=%lld ref=%lld\n",
                       r, static_cast<long long>(hVis[r]), i,
                       static_cast<long long>(got[r * k + i]), static_cast<long long>(ref[i]));
          return 17;
        }
      }
    }

    // Also test launch_topk_i64 with and without causal vis
    std::vector<int64_t> hKeys(rows * n);
    for (int r = 0; r < rows; ++r) {
      const int n_eff = std::max<int>(0, static_cast<int>(std::min<int64_t>(hVis[r], n)));
      for (int j = 0; j < n; ++j) {
        const float sc = (j < n_eff) ? hScore[r * n + j] : -std::numeric_limits<float>::infinity();
        const uint64_t u = host_score_key(sc, j) ^ 0x8000000000000000ull;
        hKeys[r * n + j] = static_cast<int64_t>(u);
      }
    }
    int64_t* dKeys = nullptr;
    cudaMalloc(&dKeys, hKeys.size() * sizeof(int64_t));
    cudaMemcpy(dKeys, hKeys.data(), hKeys.size() * sizeof(int64_t), cudaMemcpyHostToDevice);
    for (int pass = 0; pass < 2; ++pass) {
      const uint64_t vis_arg = (pass == 0) ? 0 : reinterpret_cast<uint64_t>(dVis);
      if (launch_topk_i64(reinterpret_cast<uint64_t>(dKeys), n, rows, n, k,
                          reinterpret_cast<uint64_t>(dOut), nullptr, vis_arg) != 0) {
        std::fprintf(stderr, "FAIL: launch_topk_i64 pass=%d returned error\n", pass);
        return 17;
      }
      cudaDeviceSynchronize();
      cudaMemcpy(got.data(), dOut, got.size() * sizeof(int64_t), cudaMemcpyDeviceToHost);
      for (int r = 0; r < rows; ++r) {
        std::vector<int64_t> ref(hKeys.begin() + r * n, hKeys.begin() + (r + 1) * n);
        std::nth_element(ref.begin(), ref.begin() + k, ref.end(), std::greater<int64_t>());
        ref.resize(k);
        std::sort(ref.begin(), ref.end());
        std::vector<int64_t> gv(got.begin() + r * k, got.begin() + (r + 1) * k);
        std::sort(gv.begin(), gv.end());
        if (gv != ref) {
          std::fprintf(stderr, "FAIL: topk_i64 mismatch pass=%d r=%d vis=%lld\n", pass, r,
                       static_cast<long long>(hVis[r]));
          return 17;
        }
      }
    }
    std::printf("[Wave A Radix-11 TopK] topk_indices + topk_i64 (vis/novis, ties, NaN): EXACT PASS!\n");
    cudaFree(dScore);
    cudaFree(dVis);
    cudaFree(dOut);
    cudaFree(dKeys);
  }

  // 10b. Wave C4 fused ratio==2 decode compressor exact parity test
  {
    const int R = 8, hd = 512, n_raw = 32;
    const float eps = 1e-6f;
    std::mt19937 rng_c4(20261227);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    std::vector<float> hCkv(R * hd), hCgate(R * hd), hRawKv(n_raw * hd), hRawSc(n_raw * hd);
    std::vector<__nv_bfloat16> hNormW(hd);
    for (auto& v : hCkv) v = dist(rng_c4);
    for (auto& v : hCgate) v = dist(rng_c4);
    for (auto& v : hRawKv) v = dist(rng_c4);
    for (auto& v : hRawSc) v = dist(rng_c4);
    for (auto& v : hNormW) v = f2bf(0.5f + 0.5f * dist(rng_c4));
    std::vector<int64_t> hRslot(R), hGi(2 * R);
    for (int r = 0; r < R; ++r) {
      hRslot[r] = (r * 3 + 5) % n_raw;
      hGi[2 * r] = (r * 3 + 4) % n_raw;
      hGi[2 * r + 1] = hRslot[r];  // read-after-write on same step!
    }
    float *dCkv = nullptr, *dCgate = nullptr, *dRawKv1 = nullptr, *dRawSc1 = nullptr;
    float *dRawKv2 = nullptr, *dRawSc2 = nullptr, *dKvg = nullptr, *dSg = nullptr;
    int64_t *dRslot = nullptr, *dGi = nullptr;
    __nv_bfloat16 *dNormW = nullptr, *dLat2 = nullptr, *dOutRef = nullptr, *dOutGot = nullptr;
    cudaMalloc(&dCkv, hCkv.size() * 4);
    cudaMalloc(&dCgate, hCgate.size() * 4);
    cudaMalloc(&dRawKv1, hRawKv.size() * 4);
    cudaMalloc(&dRawSc1, hRawSc.size() * 4);
    cudaMalloc(&dRawKv2, hRawKv.size() * 4);
    cudaMalloc(&dRawSc2, hRawSc.size() * 4);
    cudaMalloc(&dKvg, 2 * R * hd * 4);
    cudaMalloc(&dSg, 2 * R * hd * 4);
    cudaMalloc(&dRslot, R * 8);
    cudaMalloc(&dGi, 2 * R * 8);
    cudaMalloc(&dNormW, hd * 2);
    cudaMalloc(&dLat2, R * hd * 2);
    cudaMalloc(&dOutRef, R * hd * 2);
    cudaMalloc(&dOutGot, R * hd * 2);
    cudaMemcpy(dCkv, hCkv.data(), hCkv.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dCgate, hCgate.data(), hCgate.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dRawKv1, hRawKv.data(), hRawKv.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dRawSc1, hRawSc.data(), hRawSc.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dRawKv2, hRawKv.data(), hRawKv.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dRawSc2, hRawSc.data(), hRawSc.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dRslot, hRslot.data(), R * 8, cudaMemcpyHostToDevice);
    cudaMemcpy(dGi, hGi.data(), 2 * R * 8, cudaMemcpyHostToDevice);
    cudaMemcpy(dNormW, hNormW.data(), hd * 2, cudaMemcpyHostToDevice);

    // Reference 6-kernel path
    launch_scatter_rows(reinterpret_cast<uint64_t>(dCkv), hd * 4,
                        reinterpret_cast<uint64_t>(dRslot), reinterpret_cast<uint64_t>(dRawKv1),
                        hd * 4, hd * 4, R, nullptr);
    launch_scatter_rows(reinterpret_cast<uint64_t>(dCgate), hd * 4,
                        reinterpret_cast<uint64_t>(dRslot), reinterpret_cast<uint64_t>(dRawSc1),
                        hd * 4, hd * 4, R, nullptr);
    launch_gather_rows(reinterpret_cast<uint64_t>(dRawKv1), hd * 4,
                       reinterpret_cast<uint64_t>(dGi), reinterpret_cast<uint64_t>(dKvg),
                       hd * 4, hd * 4, 2 * R, nullptr);
    launch_gather_rows(reinterpret_cast<uint64_t>(dRawSc1), hd * 4,
                       reinterpret_cast<uint64_t>(dGi), reinterpret_cast<uint64_t>(dSg),
                       hd * 4, hd * 4, 2 * R, nullptr);
    launch_exact_compress2(reinterpret_cast<uint64_t>(dKvg), reinterpret_cast<uint64_t>(dSg),
                           reinterpret_cast<uint64_t>(dLat2), R, hd, nullptr);
    launch_exact_rms_norm(reinterpret_cast<uint64_t>(dLat2), hd,
                          reinterpret_cast<uint64_t>(dNormW), reinterpret_cast<uint64_t>(dOutRef),
                          hd, R, hd, eps, nullptr);

    // Fused 2-kernel path
    launch_scatter_pair_rows_f32(reinterpret_cast<uint64_t>(dCkv),
                                 reinterpret_cast<uint64_t>(dCgate),
                                 reinterpret_cast<uint64_t>(dRslot),
                                 reinterpret_cast<uint64_t>(dRawKv2),
                                 reinterpret_cast<uint64_t>(dRawSc2), hd, R, nullptr);
    launch_gather_compress2_rmsnorm(reinterpret_cast<uint64_t>(dRawKv2),
                                    reinterpret_cast<uint64_t>(dRawSc2),
                                    reinterpret_cast<uint64_t>(dGi),
                                    reinterpret_cast<uint64_t>(dNormW),
                                    reinterpret_cast<uint64_t>(dOutGot), R, hd, eps, nullptr);
    cudaDeviceSynchronize();

    std::vector<__nv_bfloat16> ref(R * hd), got(R * hd);
    cudaMemcpy(ref.data(), dOutRef, ref.size() * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(got.data(), dOutGot, got.size() * 2, cudaMemcpyDeviceToHost);
    float max_diff = 0.0f;
    for (size_t i = 0; i < ref.size(); ++i) {
      max_diff = std::max(max_diff, std::fabs(bf2f(ref[i]) - bf2f(got[i])));
    }
    if (max_diff > 1e-2f) {
      std::fprintf(stderr, "FAIL: fused compress2_rmsnorm max_diff=%g\n", max_diff);
      return 18;
    }
    std::printf("[Wave C4 Fused Compress2+RMSNorm] R=%d hd=%d max_diff=%g: PASS!\n", R, hd,
                max_diff);
    cudaFree(dCkv); cudaFree(dCgate); cudaFree(dRawKv1); cudaFree(dRawSc1);
    cudaFree(dRawKv2); cudaFree(dRawSc2); cudaFree(dKvg); cudaFree(dSg);
    cudaFree(dRslot); cudaFree(dGi); cudaFree(dNormW); cudaFree(dLat2);
    cudaFree(dOutRef); cudaFree(dOutGot);
  }

  // 10c. Wave C5 fused q_kv_norm_rope + rope_heads_bf16 exact parity test
  {
    const int R = 8, q_dim = 1280, hd = 512, rd_dim = 64, hl = 16, hl_stride = 32, ring_rows = 64;
    const float eps = 1e-6f;
    std::mt19937 rng_c5(20261228);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    std::vector<__nv_bfloat16> hQa(R * q_dim), hQn(q_dim), hYkv(R * hd), hKvn(hd);
    std::vector<__nv_bfloat16> hO(R * hl_stride * hd);
    std::vector<float> hCos(64 * (rd_dim / 2)), hSin(64 * (rd_dim / 2));
    for (auto& v : hQa) v = f2bf(dist(rng_c5));
    for (auto& v : hQn) v = f2bf(0.5f + 0.5f * dist(rng_c5));
    for (auto& v : hYkv) v = f2bf(dist(rng_c5));
    for (auto& v : hKvn) v = f2bf(0.5f + 0.5f * dist(rng_c5));
    for (auto& v : hO) v = f2bf(dist(rng_c5));
    for (size_t i = 0; i < hCos.size(); ++i) {
      float a = 0.05f * static_cast<float>(i);
      hCos[i] = std::cos(a);
      hSin[i] = std::sin(a);
    }
    std::vector<int64_t> hPos(R), hSlots(R);
    for (int r = 0; r < R; ++r) {
      hPos[r] = r * 5 + 3;
      hSlots[r] = (r == 2) ? -1 : (r * 7 + 1);
    }
    __nv_bfloat16 *dQa, *dQn, *dQrRef, *dQrGot, *dYkv, *dKvn, *dKRef, *dKGot, *dRing, *dO;
    float *dCos, *dSin;
    int64_t *dPos, *dSlots;
    cudaMalloc(&dQa, hQa.size() * 2); cudaMalloc(&dQn, hQn.size() * 2);
    cudaMalloc(&dQrRef, hQa.size() * 2); cudaMalloc(&dQrGot, hQa.size() * 2);
    cudaMalloc(&dYkv, hYkv.size() * 2); cudaMalloc(&dKvn, hKvn.size() * 2);
    cudaMalloc(&dKRef, hYkv.size() * 2); cudaMalloc(&dKGot, hYkv.size() * 2);
    cudaMalloc(&dRing, ring_rows * hd * 2); cudaMalloc(&dO, hO.size() * 2);
    cudaMalloc(&dCos, hCos.size() * 4); cudaMalloc(&dSin, hSin.size() * 4);
    cudaMalloc(&dPos, R * 8); cudaMalloc(&dSlots, R * 8);
    cudaMemcpy(dQa, hQa.data(), hQa.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dQn, hQn.data(), hQn.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dYkv, hYkv.data(), hYkv.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dKvn, hKvn.data(), hKvn.size() * 2, cudaMemcpyHostToDevice);
    cudaMemset(dRing, 0, ring_rows * hd * 2);
    cudaMemcpy(dO, hO.data(), hO.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dCos, hCos.data(), hCos.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dSin, hSin.data(), hSin.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dPos, hPos.data(), R * 8, cudaMemcpyHostToDevice);
    cudaMemcpy(dSlots, hSlots.data(), R * 8, cudaMemcpyHostToDevice);

    // Reference: exact_rms_norm + exact_rope
    launch_exact_rms_norm(reinterpret_cast<uint64_t>(dQa), q_dim,
                          reinterpret_cast<uint64_t>(dQn), reinterpret_cast<uint64_t>(dQrRef),
                          q_dim, R, q_dim, eps, nullptr);
    launch_exact_rms_norm(reinterpret_cast<uint64_t>(dYkv), hd,
                          reinterpret_cast<uint64_t>(dKvn), reinterpret_cast<uint64_t>(dKRef),
                          hd, R, hd, eps, nullptr);
    launch_exact_rope(reinterpret_cast<uint64_t>(dKRef), hd, hd - rd_dim,
                      reinterpret_cast<uint64_t>(dCos), reinterpret_cast<uint64_t>(dSin),
                      reinterpret_cast<uint64_t>(dPos), R, rd_dim / 2, false, nullptr);

    // Fused Wave C5 kernel
    launch_q_kv_norm_rope(reinterpret_cast<uint64_t>(dQa), reinterpret_cast<uint64_t>(dQn),
                          reinterpret_cast<uint64_t>(dQrGot), q_dim,
                          reinterpret_cast<uint64_t>(dYkv), reinterpret_cast<uint64_t>(dKvn),
                          reinterpret_cast<uint64_t>(dCos), reinterpret_cast<uint64_t>(dSin),
                          reinterpret_cast<uint64_t>(dPos), reinterpret_cast<uint64_t>(dRing),
                          ring_rows, reinterpret_cast<uint64_t>(dSlots),
                          reinterpret_cast<uint64_t>(dKGot), hd, rd_dim, R, eps, nullptr);
    // Forward + inverse rope_heads_bf16 round-trip check
    launch_rope_heads_bf16(reinterpret_cast<uint64_t>(dO), hl_stride,
                           reinterpret_cast<uint64_t>(dCos), reinterpret_cast<uint64_t>(dSin),
                           reinterpret_cast<uint64_t>(dPos), R, hl, hd, rd_dim, false, nullptr);
    launch_rope_heads_bf16(reinterpret_cast<uint64_t>(dO), hl_stride,
                           reinterpret_cast<uint64_t>(dCos), reinterpret_cast<uint64_t>(dSin),
                           reinterpret_cast<uint64_t>(dPos), R, hl, hd, rd_dim, true, nullptr);
    cudaDeviceSynchronize();

    std::vector<__nv_bfloat16> qr0(R * q_dim), qr1(R * q_dim), k0(R * hd), k1(R * hd);
    std::vector<__nv_bfloat16> ring(ring_rows * hd), o1(hO.size());
    cudaMemcpy(qr0.data(), dQrRef, qr0.size() * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(qr1.data(), dQrGot, qr1.size() * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(k0.data(), dKRef, k0.size() * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(k1.data(), dKGot, k1.size() * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(ring.data(), dRing, ring.size() * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(o1.data(), dO, o1.size() * 2, cudaMemcpyDeviceToHost);

    float dq = 0.0f, dk = 0.0f, dr = 0.0f, drope = 0.0f;
    for (size_t i = 0; i < qr0.size(); ++i) dq = std::max(dq, std::fabs(bf2f(qr0[i]) - bf2f(qr1[i])));
    for (size_t i = 0; i < k0.size(); ++i) dk = std::max(dk, std::fabs(bf2f(k0[i]) - bf2f(k1[i])));
    for (int r = 0; r < R; ++r) {
      if (hSlots[r] >= 0) {
        for (int c = 0; c < hd; ++c)
          dr = std::max(dr, std::fabs(bf2f(k1[r * hd + c]) - bf2f(ring[hSlots[r] * hd + c])));
      }
    }
    for (size_t i = 0; i < hO.size(); ++i) drope = std::max(drope, std::fabs(bf2f(hO[i]) - bf2f(o1[i])));
    if (dq > 2e-2f || dk > 2e-2f || dr > 0.0f || drope > 5e-2f) {
      std::fprintf(stderr, "FAIL: Wave C5 norm/rope dq=%g dk=%g dr=%g drope=%g\n", dq, dk, dr, drope);
      return 19;
    }
    std::printf("[Wave C5 Fused Q+KV NormRoPE + RopeHeads] dq=%g dk=%g dr=%g rope_rt=%g: PASS!\n",
                dq, dk, dr, drope);
    cudaFree(dQa); cudaFree(dQn); cudaFree(dQrRef); cudaFree(dQrGot);
    cudaFree(dYkv); cudaFree(dKvn); cudaFree(dKRef); cudaFree(dKGot);
    cudaFree(dRing); cudaFree(dO); cudaFree(dCos); cudaFree(dSin);
    cudaFree(dPos); cudaFree(dSlots);
  }

  // 10d. Wave C3 cuBLASLt NVFP4 prefill dense accuracy + strided ldy + silicon speed test
  {
    const int M = 512, N = 256, K = 512, ldy = 512;
    std::mt19937 rng_c3(20261229);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
    std::vector<uint8_t> hW(N * K), hS((N / 32) * (K / 32));
    std::vector<__nv_bfloat16> hX(M * K);
    for (auto& s : hS) s = 127u;
    for (auto& w : hW) {
      w = static_cast<uint8_t>(__nv_cvt_float_to_fp8(dist(rng_c3), __NV_SATFINITE, __NV_E4M3));
    }
    for (auto& x : hX) x = f2bf(dist(rng_c3));

    void *dW = nullptr, *dS = nullptr, *dX = nullptr, *dYref = nullptr, *dYnv = nullptr, *dWS = nullptr;
    void *dQ4 = nullptr, *dSF = nullptr;
    const size_t n_pad128 = ((N + 127) / 128) * 128;
    const size_t kb_pad4 = (((K >> 4) + 3) / 4) * 4;
    cudaMalloc(&dW, hW.size()); cudaMalloc(&dS, hS.size());
    cudaMalloc(&dX, hX.size() * 2);
    cudaMalloc(&dYref, M * ldy * 2); cudaMalloc(&dYnv, M * ldy * 2);
    cudaMalloc(&dWS, N * K * 2);
    cudaMalloc(&dQ4, N * (K / 2)); cudaMalloc(&dSF, n_pad128 * kb_pad4);
    cudaMemcpy(dW, hW.data(), hW.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dS, hS.data(), hS.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dX, hX.data(), hX.size() * 2, cudaMemcpyHostToDevice);
    cudaMemset(dYref, 0, M * ldy * 2);
    cudaMemset(dYnv, 0, M * ldy * 2);

    std::string nv_err;
    if (!Dsv41NativeKernels::quantize_fp8_32x32_to_nvfp4_ue4m3(
            nullptr, reinterpret_cast<uint64_t>(dW), reinterpret_cast<uint64_t>(dS),
            reinterpret_cast<uint64_t>(dQ4), reinterpret_cast<uint64_t>(dSF), N, K, nv_err)) {
      std::fprintf(stderr, "FAIL: quantize_fp8_32x32_to_nvfp4_ue4m3: %s\n", nv_err.c_str());
      return 20;
    }
    Dsv41Linear lin{};
    lin.words = reinterpret_cast<uint64_t>(dW);
    lin.scales = reinterpret_cast<uint64_t>(dS);
    lin.k = K; lin.n = N; lin.fmt = 1;
    Dsv41NativeKernels::set_force_exact_moe(true);
    if (!nk.linear(nullptr, lin, reinterpret_cast<uint64_t>(dX), K,
                   reinterpret_cast<uint64_t>(dYref), ldy, Exl3DType::BF16, M,
                   reinterpret_cast<uint64_t>(dWS), nullptr, nv_err)) {
      std::fprintf(stderr, "FAIL: exact ref linear: %s\n", nv_err.c_str());
      return 20;
    }
    Dsv41NativeKernels::set_force_exact_moe(false);
    lin.nvfp4_words = reinterpret_cast<uint64_t>(dQ4);
    lin.nvfp4_scales = reinterpret_cast<uint64_t>(dSF);
    if (!nk.linear(nullptr, lin, reinterpret_cast<uint64_t>(dX), K,
                   reinterpret_cast<uint64_t>(dYnv), ldy, Exl3DType::BF16, M,
                   reinterpret_cast<uint64_t>(dWS), nullptr, nv_err)) {
      std::fprintf(stderr, "FAIL: NVFP4 linear: %s\n", nv_err.c_str());
      return 20;
    }
    cudaDeviceSynchronize();
    std::vector<__nv_bfloat16> yref(M * ldy), ynv(M * ldy);
    cudaMemcpy(yref.data(), dYref, yref.size() * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(ynv.data(), dYnv, ynv.size() * 2, cudaMemcpyDeviceToHost);
    double dot = 0, n1 = 0, n2 = 0;
    for (int m = 0; m < M; ++m) {
      for (int n = 0; n < N; ++n) {
        double a = bf2f(yref[m * ldy + n]), b = bf2f(ynv[m * ldy + n]);
        dot += a * b; n1 += a * a; n2 += b * b;
      }
      for (int n = N; n < ldy; ++n) {
        if (bf2f(ynv[m * ldy + n]) != 0.0f) {
          std::fprintf(stderr, "FAIL: NVFP4 strided ldy clobbered padding col %d\n", n);
          return 20;
        }
      }
    }
    const double cos_nv = dot / (std::sqrt(n1) * std::sqrt(n2));
    if (!(cos_nv > 0.985)) {
      std::fprintf(stderr, "FAIL: NVFP4 linear cos=%.6f (< 0.985)\n", cos_nv);
      return 20;
    }
    std::printf("[Wave C3 cuBLASLt NVFP4 Prefill] M=%d N=%d K=%d ldy=%d cos=%.6f: PASS!\n",
                M, N, K, ldy, cos_nv);
    cudaFree(dW); cudaFree(dS); cudaFree(dX); cudaFree(dYref); cudaFree(dYnv);
    cudaFree(dWS); cudaFree(dQ4); cudaFree(dSF);
  }

  // Wave D2 tests: (a) Blackwell 256-bit W=576 W2 row9 vs exact CPU/reference,
  // (b) batched wo_a[0..7] bit-exact vs per-group linear(),
  // (c) sharded local_argmax + reduce_sharded_argmax exact tie-breaking vs full-vocab argmax.
  {
    // (a) W=576 H=512 E=12 routed MoE (exercises k_mxfp4_decode_w2_v8_row9)
    const int E = 12, H = 512, W = 576, top_k = 6, slots = 7, R = 32;
    std::mt19937 rng_d2(20261230);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<uint8_t> hW1(E * W * (H / 2)), hS1(E * W * (H / 32), 127u);
    std::vector<uint8_t> hW3(E * W * (H / 2)), hS3(E * W * (H / 32), 127u);
    std::vector<uint8_t> hW2(E * H * (W / 2)), hS2(E * H * (W / 32), 127u);
    for (auto& v : hW1) v = static_cast<uint8_t>(rng_d2() & 0x77u);
    for (auto& v : hW3) v = static_cast<uint8_t>(rng_d2() & 0x77u);
    for (auto& v : hW2) v = static_cast<uint8_t>(rng_d2() & 0x77u);
    std::vector<__nv_bfloat16> hX(R * H);
    for (auto& x : hX) x = f2bf(dist(rng_d2));
    std::vector<int32_t> hPick(R * slots, -1);
    std::vector<float> hWts(R * slots, 0.0f);
    for (int r = 0; r < R; ++r) {
      for (int k = 0; k < top_k; ++k) {
        hPick[r * slots + k] = (r * 3 + k * 2) % E;
        hWts[r * slots + k] = 0.2f;
      }
    }
    void *dW1 = nullptr, *dS1 = nullptr, *dW3 = nullptr, *dS3 = nullptr, *dW2 = nullptr,
         *dS2 = nullptr, *dX = nullptr, *dPick = nullptr, *dWts = nullptr, *dOut1 = nullptr,
         *dOut2 = nullptr, *dScr = nullptr;
    cudaMalloc(&dW1, hW1.size()); cudaMalloc(&dS1, hS1.size());
    cudaMalloc(&dW3, hW3.size()); cudaMalloc(&dS3, hS3.size());
    cudaMalloc(&dW2, hW2.size()); cudaMalloc(&dS2, hS2.size());
    cudaMalloc(&dX, hX.size() * 2);
    cudaMalloc(&dPick, hPick.size() * 4); cudaMalloc(&dWts, hWts.size() * 4);
    cudaMalloc(&dOut1, R * H * 4); cudaMalloc(&dOut2, R * H * 4);
    cudaMalloc(&dScr, R * (top_k + 2) * W * 2);
    cudaMemcpy(dW1, hW1.data(), hW1.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dS1, hS1.data(), hS1.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dW3, hW3.data(), hW3.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dS3, hS3.data(), hS3.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dW2, hW2.data(), hW2.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dS2, hS2.data(), hS2.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dX, hX.data(), hX.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dPick, hPick.data(), hPick.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dWts, hWts.data(), hWts.size() * 4, cudaMemcpyHostToDevice);
    Dsv41Experts ex{};
    ex.is_native = true; ex.count = E + 1; ex.dims = H; ex.width = W;
    ex.mxfp4_w1 = reinterpret_cast<uint64_t>(dW1); ex.mxfp4_s1 = reinterpret_cast<uint64_t>(dS1);
    ex.mxfp4_w3 = reinterpret_cast<uint64_t>(dW3); ex.mxfp4_s3 = reinterpret_cast<uint64_t>(dS3);
    ex.mxfp4_w2 = reinterpret_cast<uint64_t>(dW2); ex.mxfp4_s2 = reinterpret_cast<uint64_t>(dS2);
    std::string d2_err;
    if (!nk.reserve(R, top_k, E, W, H, d2_err) ||
        !nk.experts(nullptr, ex, reinterpret_cast<uint64_t>(dX), H,
                    reinterpret_cast<uint64_t>(dPick), reinterpret_cast<uint64_t>(dWts),
                    reinterpret_cast<uint64_t>(dOut1), reinterpret_cast<uint64_t>(dScr), R, slots,
                    10.0f, d2_err)) {
      std::fprintf(stderr, "FAIL: Wave D2 W=576 v8 row9 experts failed: %s\n", d2_err.c_str());
      return 21;
    }
    // Compare against R=1 single-row exact path (row by row)
    for (int r = 0; r < R; ++r) {
      if (!nk.experts(nullptr, ex, reinterpret_cast<uint64_t>(dX) + r * H * 2, H,
                      reinterpret_cast<uint64_t>(dPick) + r * slots * 4,
                      reinterpret_cast<uint64_t>(dWts) + r * slots * 4,
                      reinterpret_cast<uint64_t>(dOut2) + r * H * 4,
                      reinterpret_cast<uint64_t>(dScr), 1, slots, 10.0f, d2_err)) {
        std::fprintf(stderr, "FAIL: Wave D2 W=576 ref row %d failed: %s\n", r, d2_err.c_str());
        return 21;
      }
    }
    cudaDeviceSynchronize();
    std::vector<float> o1(R * H), o2(R * H);
    cudaMemcpy(o1.data(), dOut1, o1.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(o2.data(), dOut2, o2.size() * 4, cudaMemcpyDeviceToHost);
    float ma_w2 = 0.0f;
    const double db_w2 = sqnr_db(o2, o1, ma_w2);
    if (!(db_w2 > 110.0)) {
      std::fprintf(stderr, "FAIL: Wave D2 W=576 v8 row9 SQNR=%.2f dB max_abs=%.6f\n", db_w2, ma_w2);
      return 21;
    }
    std::printf("[Wave D2 W=576 s8-na MoE] R=%d SQNR=%.2f dB max_abs=%.6f: PASS!\n",
                R, db_w2, ma_w2);
    cudaFree(dW1); cudaFree(dS1); cudaFree(dW3); cudaFree(dS3); cudaFree(dW2); cudaFree(dS2);
    cudaFree(dX); cudaFree(dPick); cudaFree(dWts); cudaFree(dOut1); cudaFree(dOut2); cudaFree(dScr);

    // (b) Fused batched wo_a[0..7] vs 8 separate linear() calls
    const int G = 8, M = 32, N = 128, K = 512, ldx = G * K, ldy = G * N;
    std::vector<__nv_bfloat16> hXw(M * ldx);
    for (auto& x : hXw) x = f2bf(dist(rng_d2));
    void *dXw = nullptr, *dYref = nullptr, *dYbat = nullptr;
    cudaMalloc(&dXw, hXw.size() * 2);
    cudaMalloc(&dYref, M * ldy * 2); cudaMalloc(&dYbat, M * ldy * 2);
    cudaMemcpy(dXw, hXw.data(), hXw.size() * 2, cudaMemcpyHostToDevice);
    Dsv41Linear woa[G]{};
    std::vector<void*> wbufs;
    for (int g = 0; g < G; ++g) {
      std::vector<uint8_t> qw(N * (K / 2));
      std::vector<__half> qs(N * (K / 32));
      for (auto& b : qw) b = static_cast<uint8_t>(rng_d2() & 0x77u);
      for (auto& s : qs) s = __float2half(0.25f);
      void *dqw = nullptr, *dqs = nullptr;
      cudaMalloc(&dqw, qw.size()); cudaMalloc(&dqs, qs.size() * 2);
      cudaMemcpy(dqw, qw.data(), qw.size(), cudaMemcpyHostToDevice);
      cudaMemcpy(dqs, qs.data(), qs.size() * 2, cudaMemcpyHostToDevice);
      wbufs.push_back(dqw); wbufs.push_back(dqs);
      woa[g].words = 1; woa[g].fmt = 1; woa[g].n = N; woa[g].k = K;
      woa[g].fp4_words = reinterpret_cast<uint64_t>(dqw);
      woa[g].fp4_scales = reinterpret_cast<uint64_t>(dqs);
      if (!nk.linear(nullptr, woa[g], reinterpret_cast<uint64_t>(dXw) + g * K * 2, ldx,
                     reinterpret_cast<uint64_t>(dYref) + g * N * 2, ldy, Exl3DType::BF16, M, 0,
                     nullptr, d2_err)) {
        std::fprintf(stderr, "FAIL: wo_a ref linear[%d] failed: %s\n", g, d2_err.c_str());
        return 22;
      }
    }
    if (!nk.linear_wo_a_batched(nullptr, woa, G, reinterpret_cast<uint64_t>(dXw), ldx, K,
                                reinterpret_cast<uint64_t>(dYbat), ldy, M)) {
      std::fprintf(stderr, "FAIL: linear_wo_a_batched returned false\n");
      return 22;
    }
    cudaDeviceSynchronize();
    std::vector<__nv_bfloat16> yr(M * ldy), yb(M * ldy);
    cudaMemcpy(yr.data(), dYref, yr.size() * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(yb.data(), dYbat, yb.size() * 2, cudaMemcpyDeviceToHost);
    std::vector<float> yrf(yr.size()), ybf(yb.size());
    for (size_t i = 0; i < yr.size(); ++i) { yrf[i] = bf2f(yr[i]); ybf[i] = bf2f(yb[i]); }
    float ma_woa = 0.0f;
    const double db_woa = sqnr_db(yrf, ybf, ma_woa);
    if (!(db_woa > 100.0)) {
      std::fprintf(stderr, "FAIL: linear_wo_a_batched SQNR=%.2f dB max_abs=%.6f\n", db_woa, ma_woa);
      return 22;
    }
    std::printf("[Wave D2 Batched wo_a[0..7]] M=%d G=%d SQNR=%.2f dB max_abs=%.6f: PASS!\n",
                M, G, db_woa, ma_woa);
    for (void* p : wbufs) cudaFree(p);
    cudaFree(dXw); cudaFree(dYref); cudaFree(dYbat);

    // (c) Sharded greedy argmax vs full-vocab argmax (odd R=15 -> 4-float aligned stride + ties!)
    const int WLD = 4, SH = 1024, V = WLD * SH, RA = 15;
    const size_t pair_stride = ((RA * 2 + 3) / 4) * 4;
    std::vector<float> hLog(RA * V);
    for (auto& v : hLog) v = dist(rng_d2);
    // Inject exact ties across ranks (rank 1 vs rank 3 -> must pick rank 1!)
    hLog[0 * V + 1 * SH + 77] = 9.5f;
    hLog[0 * V + 3 * SH + 12] = 9.5f;
    hLog[5 * V + 0 * SH + 3] = 12.25f;
    hLog[5 * V + 2 * SH + 3] = 12.25f;
    void *dLog = nullptr, *dPairs = nullptr, *dOutRef = nullptr, *dOutSh = nullptr;
    cudaMalloc(&dLog, hLog.size() * 4);
    cudaMalloc(&dPairs, WLD * pair_stride * 4);
    cudaMalloc(&dOutRef, RA * 4); cudaMalloc(&dOutSh, RA * 4);
    cudaMemcpy(dLog, hLog.data(), hLog.size() * 4, cudaMemcpyHostToDevice);
    launch_argmax_rows_f32(reinterpret_cast<uint64_t>(dLog), V, V, RA,
                           reinterpret_cast<uint64_t>(dOutRef), nullptr);
    for (int k = 0; k < WLD; ++k) {
      launch_local_argmax_rows_f32(reinterpret_cast<uint64_t>(dLog) + k * SH * 4, V, SH, RA,
                                   reinterpret_cast<uint64_t>(dPairs) + k * pair_stride * 4,
                                   nullptr);
    }
    launch_reduce_sharded_argmax_f32(reinterpret_cast<uint64_t>(dPairs), RA, pair_stride, WLD, SH,
                                     reinterpret_cast<uint64_t>(dOutSh), nullptr);
    cudaDeviceSynchronize();
    std::vector<uint32_t> aref(RA), ash(RA);
    cudaMemcpy(aref.data(), dOutRef, RA * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(ash.data(), dOutSh, RA * 4, cudaMemcpyDeviceToHost);
    for (int r = 0; r < RA; ++r) {
      if (aref[r] != ash[r]) {
        std::fprintf(stderr, "FAIL: sharded argmax mismatch row %d: ref=%u got=%u\n", r, aref[r], ash[r]);
        return 23;
      }
    }
    std::printf("[Wave D2 Sharded Greedy Argmax] R=%d world=%d exact_tie_match: PASS!\n", RA, WLD);
    cudaFree(dLog); cudaFree(dPairs); cudaFree(dOutRef); cudaFree(dOutSh);
  }

  // Wave D4 test: Fused native sqrtsoftplus router + bias-steered top-k + in-register OEA prune
  {
    const int R = 32, E = 384, top_k = 6, slots = 7, shared_id = E;
    const float rscale = 1.5f;
    std::mt19937 rng_d4(20261231);
    std::uniform_real_distribution<float> dist(-3.0f, 3.0f);
    std::vector<float> hLog(R * E), hBias(E);
    for (auto& v : hLog) v = dist(rng_d4);
    for (auto& v : hBias) v = dist(rng_d4) * 0.25f;
    // Inject a big logit (> 20) to verify softplus threshold branch
    hLog[0 * E + 17] = 25.5f;

    void *dLog = nullptr, *dBias = nullptr, *dPick = nullptr, *dWts = nullptr;
    cudaMalloc(&dLog, hLog.size() * 4);
    cudaMalloc(&dBias, hBias.size() * 4);
    cudaMalloc(&dPick, R * slots * 4);
    cudaMalloc(&dWts, R * slots * 4);
    cudaMemcpy(dLog, hLog.data(), hLog.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dBias, hBias.data(), hBias.size() * 4, cudaMemcpyHostToDevice);

    for (int mode = 0; mode < 2; ++mode) {
      const float oea_t = (mode == 0) ? 0.0f : 0.72f;
      const int oea_mk = (mode == 0) ? top_k : 3;
      if (launch_dsv41_route_topk_oea(
              reinterpret_cast<uint64_t>(dLog), reinterpret_cast<uint64_t>(dBias),
              reinterpret_cast<uint64_t>(dPick), reinterpret_cast<uint64_t>(dWts), R, E, top_k,
              slots, shared_id, rscale, oea_mk, oea_t, true, nullptr) != 0) {
        std::fprintf(stderr, "FAIL: launch_dsv41_route_topk_oea failed\n");
        return 24;
      }
      cudaDeviceSynchronize();
      std::vector<int32_t> gPick(R * slots);
      std::vector<float> gWts(R * slots);
      cudaMemcpy(gPick.data(), dPick, gPick.size() * 4, cudaMemcpyDeviceToHost);
      cudaMemcpy(gWts.data(), dWts, gWts.size() * 4, cudaMemcpyDeviceToHost);

      float max_w_diff = 0.0f;
      for (int r = 0; r < R; ++r) {
        std::vector<std::tuple<float, int, float>> sc(E);
        for (int e = 0; e < E; ++e) {
          float x = hLog[r * E + e];
          float sp = (x > 20.0f) ? x : std::log1p(std::exp(x));
          float s = std::sqrt(std::max(sp, 0.0f));
          sc[e] = {s + hBias[e], -e, s};
        }
        std::sort(sc.begin(), sc.end(), [](const auto& a, const auto& b) {
          if (std::get<0>(a) != std::get<0>(b)) return std::get<0>(a) > std::get<0>(b);
          return std::get<1>(a) > std::get<1>(b);
        });
        std::vector<int32_t> rp(slots, shared_id);
        std::vector<float> rw(slots, 1.0f);
        float sum_s = 0.0f;
        for (int k = 0; k < top_k; ++k) sum_s += std::get<2>(sc[k]);
        float w_tot = 0.0f;
        for (int k = 0; k < top_k; ++k) {
          rp[k] = -std::get<1>(sc[k]);
          rw[k] = std::get<2>(sc[k]) * (rscale / (sum_s + 1e-20f));
          w_tot += rw[k];
        }
        if (oea_t > 0.0f) {
          std::vector<int> ord(top_k);
          for (int k = 0; k < top_k; ++k) ord[k] = k;
          std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return rw[a] > rw[b]; });
          float cum = 0.0f;
          int kept = 0;
          for (int i = 0; i < top_k; ++i) {
            cum += rw[ord[i]];
            ++kept;
            if (kept >= oea_mk && cum >= oea_t * w_tot) break;
          }
          if (kept < top_k) {
            for (int i = kept; i < top_k; ++i) { rp[ord[i]] = -1; rw[ord[i]] = 0.0f; }
            for (int i = 0; i < kept; ++i) rw[ord[i]] *= (w_tot / cum);
          }
        }
        for (int s = 0; s < slots; ++s) {
          if (rp[s] != gPick[r * slots + s]) {
            std::fprintf(stderr, "FAIL: route_topk_oea mode=%d r=%d s=%d pick ref=%d got=%d\n",
                         mode, r, s, rp[s], gPick[r * slots + s]);
            return 24;
          }
          max_w_diff = std::max(max_w_diff, std::fabs(rw[s] - gWts[r * slots + s]));
        }
      }
      if (!(max_w_diff < 1e-5f)) {
        std::fprintf(stderr, "FAIL: route_topk_oea mode=%d max_w_diff=%.6g\n", mode, max_w_diff);
        return 24;
      }
      std::printf("[Wave D4 Fused Route+TopK+OEA] mode=%d R=%d E=%d max_w_diff=%.2e: PASS!\n",
                  mode, R, E, max_w_diff);
    }
    cudaFree(dLog); cudaFree(dBias); cudaFree(dPick); cudaFree(dWts);
  }

  // 10f. Wave E tests: Fused HC-Pre -> NVFP4 (bit-exact single & 4-band) + Prefill OEA (R=4096, E=384)
  if (!run_waveE_hc_nvfp4_and_prefill_oea_tests(nk, rng)) return 24;

  // 10g. Wave G18 tests: 0-ULP Fused Decode HC-Post+RMSNorm (+ CUDA Graph) & BF16->FP16 outlier clamp
  if (!run_waveG18_hc_post_norm_and_f16_clamp_tests(rng)) return 25;

  // 11. SM121a silicon microbenchmark (H_32 MXFP4 vs MXFP8 dense, W4A4 Pair vs Direct-BF16 MoE)
  run_cycle4_silicon_microbench(nk);

  std::printf("ALL DSV41 NATIVE MXFP4 + FP8 + BF16 + TC MOE + CUDA GRAPH + ROPE + TP=4 TESTS PASS!\n");
  return 0;
}
