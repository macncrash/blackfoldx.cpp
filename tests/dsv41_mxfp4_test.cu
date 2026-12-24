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
      if (db < 48.0) return 2;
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
      if (db < 32.0) return 2;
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
    const char* w4a8_env = std::getenv("BLACKFOLD_DSV41_W4A8");
    const bool w4a8_on = !w4a8_env || w4a8_env[0] != '0';
    std::printf("[%s + Shared FP8 H=192 R=256] SQNR=%.2f dB max_abs=%.6f\n",
                w4a8_on ? "W4A8" : "W4A4", db, ma);
    const double min_db = w4a8_on ? 26.0 : 14.0;
    if (db < min_db) {
      std::fprintf(stderr, "FAIL: W4A8+Shared SQNR %.2f < %.1f dB\n", db, min_db);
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

  std::printf("ALL DSV41 NATIVE MXFP4 + FP8 + BF16 + TC MOE + CUDA GRAPH + ROPE + TP=4 TESTS PASS!\n");
  return 0;
}
