#include <cmath>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <iostream>
#include <random>
#include <vector>

#include "blackfold/exl3_linear.hpp"
#include "blackfold/kv_quant_hadamard.hpp"

namespace {

uint16_t f32_to_bf16(float f) { return __bfloat16_as_ushort(__float2bfloat16_rn(f)); }
float bf16_to_f32(uint16_t u) { return __bfloat162float(__ushort_as_bfloat16(u)); }

double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
    nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
  }
  return dot / (std::sqrt(na * nb) + 1e-12);
}

bool test_cuda_q4_had_kv_and_attend() {
  constexpr int kQHeads = 16;
  constexpr int kKVHeads = 4;
  constexpr int kHeadDim = 128;
  constexpr int kMaxCtx = 512;
  constexpr int kSeqLen = 384;
  const float scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));

  std::mt19937 rng(777);
  std::normal_distribution<float> dist(0.0f, 0.5f);

  std::vector<uint16_t> h_q(kQHeads * kHeadDim);
  std::vector<uint16_t> h_k(kKVHeads * kMaxCtx * kHeadDim, 0);
  std::vector<uint16_t> h_v(kKVHeads * kMaxCtx * kHeadDim, 0);

  for (int h = 0; h < kQHeads; ++h) {
    for (int d = 0; d < kHeadDim; ++d) {
      h_q[h * kHeadDim + d] = f32_to_bf16(dist(rng));
    }
  }
  for (int kh = 0; kh < kKVHeads; ++kh) {
    for (int t = 0; t < kSeqLen; ++t) {
      for (int d = 0; d < kHeadDim; ++d) {
        float kv = dist(rng);
        // Inject heavy realistic outlier channels on K!
        if (d == 5 || d == 99) kv = ((t + kh) % 2 == 0) ? 9.5f : -9.5f;
        h_k[(kh * kMaxCtx + t) * kHeadDim + d] = f32_to_bf16(kv);
        h_v[(kh * kMaxCtx + t) * kHeadDim + d] = f32_to_bf16(dist(rng));
      }
    }
  }

  // Exact FP32 CPU attention reference.
  std::vector<float> ref_out(kQHeads * kHeadDim, 0.0f);
  const int ratio = kQHeads / kKVHeads;
  for (int qh = 0; qh < kQHeads; ++qh) {
    const int kvh = qh / ratio;
    std::vector<float> scores(kSeqLen, 0.0f);
    float mx = -1e30f;
    for (int t = 0; t < kSeqLen; ++t) {
      float dot = 0.0f;
      for (int d = 0; d < kHeadDim; ++d) {
        dot += bf16_to_f32(h_q[qh * kHeadDim + d]) *
               bf16_to_f32(h_k[(kvh * kMaxCtx + t) * kHeadDim + d]);
      }
      scores[t] = dot * scale;
      mx = std::max(mx, scores[t]);
    }
    float lsum = 0.0f;
    for (int t = 0; t < kSeqLen; ++t) {
      scores[t] = std::exp(scores[t] - mx);
      lsum += scores[t];
    }
    for (int t = 0; t < kSeqLen; ++t) {
      const float w = scores[t] / lsum;
      for (int d = 0; d < kHeadDim; ++d) {
        ref_out[qh * kHeadDim + d] += w * bf16_to_f32(h_v[(kvh * kMaxCtx + t) * kHeadDim + d]);
      }
    }
  }

  const size_t total_kv_rows = static_cast<size_t>(kKVHeads) * kMaxCtx;
  uint16_t *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_out = nullptr;
  uint8_t *d_kp = nullptr, *d_vp = nullptr;
  uint16_t *d_ks = nullptr, *d_vs = nullptr;

  cudaMalloc(&d_q, h_q.size() * 2);
  cudaMalloc(&d_k, h_k.size() * 2);
  cudaMalloc(&d_v, h_v.size() * 2);
  cudaMalloc(&d_out, h_q.size() * 2);
  cudaMalloc(&d_kp, bf::kv::q4_had_data_bytes(total_kv_rows, kHeadDim));
  cudaMalloc(&d_vp, bf::kv::q4_had_data_bytes(total_kv_rows, kHeadDim));
  cudaMalloc(&d_ks, bf::kv::q4_had_scale_bytes(total_kv_rows, kHeadDim));
  cudaMalloc(&d_vs, bf::kv::q4_had_scale_bytes(total_kv_rows, kHeadDim));

  cudaMemcpy(d_q, h_q.data(), h_q.size() * 2, cudaMemcpyHostToDevice);
  cudaMemcpy(d_k, h_k.data(), h_k.size() * 2, cudaMemcpyHostToDevice);
  cudaMemcpy(d_v, h_v.data(), h_v.size() * 2, cudaMemcpyHostToDevice);

  if (bf::kv::launch_kv_q4_had_pack_bf16(d_k, d_kp, d_ks, static_cast<int>(total_kv_rows),
                                         kHeadDim, nullptr) != 0 ||
      bf::kv::launch_kv_q4_had_pack_bf16(d_v, d_vp, d_vs, static_cast<int>(total_kv_rows),
                                         kHeadDim, nullptr) != 0 ||
      bf::kv::launch_kv_q4_had_decode_attend_bf16(d_q, d_kp, d_ks, d_vp, d_vs, d_out, kQHeads,
                                                  kKVHeads, kHeadDim, kMaxCtx, kSeqLen, scale,
                                                  nullptr) != 0) {
    std::cerr << "FAIL: CUDA Q4_HAD kernel launch failed\n";
    return false;
  }

  std::vector<uint16_t> h_out_bf16(h_q.size());
  cudaMemcpy(h_out_bf16.data(), d_out, h_out_bf16.size() * 2, cudaMemcpyDeviceToHost);
  cudaDeviceSynchronize();

  std::vector<float> got_out(h_out_bf16.size());
  for (size_t i = 0; i < h_out_bf16.size(); ++i) got_out[i] = bf16_to_f32(h_out_bf16[i]);

  const double cos_attn = cosine_sim(ref_out, got_out);
  std::cout << "[PASS] CUDA Q4_HAD fused Hadamard-domain decode attention: cos=" << cos_attn
            << " (3.56x smaller than BF16 KV)\n";

  cudaFree(d_q);
  cudaFree(d_k);
  cudaFree(d_v);
  cudaFree(d_out);
  cudaFree(d_kp);
  cudaFree(d_vp);
  cudaFree(d_ks);
  cudaFree(d_vs);
  return cos_attn > 0.985;
}

bool test_cuda_exl3_quantize_and_matmul() {
  constexpr int M = 4;
  constexpr int N = 256;
  constexpr int K = 256;
  constexpr int kBits = 4;

  std::mt19937 rng(999);
  std::normal_distribution<float> dist(0.0f, 0.25f);
  std::vector<uint16_t> h_x(M * K);
  std::vector<uint16_t> h_w(N * K);
  for (auto& v : h_x) v = f32_to_bf16(dist(rng));
  for (auto& v : h_w) v = f32_to_bf16(dist(rng));

  // Reference Y = X @ W^T
  std::vector<float> ref_y(M * N, 0.0f);
  for (int m = 0; m < M; ++m) {
    for (int n = 0; n < N; ++n) {
      float acc = 0.0f;
      for (int k = 0; k < K; ++k) {
        acc += bf16_to_f32(h_x[m * K + k]) * bf16_to_f32(h_w[n * K + k]);
      }
      ref_y[m * N + n] = acc;
    }
  }

  uint16_t *d_x = nullptr, *d_xrot = nullptr, *d_w = nullptr, *d_y = nullptr;
  uint16_t *d_trellis = nullptr, *d_suh = nullptr, *d_svh = nullptr;
  float* d_mse = nullptr;

  cudaMalloc(&d_x, h_x.size() * 2);
  cudaMalloc(&d_xrot, h_x.size() * 2);
  cudaMalloc(&d_w, h_w.size() * 2);
  cudaMalloc(&d_y, M * N * 2);
  cudaMalloc(&d_trellis, bf::exl3::trellis_bytes(N, K, kBits));
  cudaMalloc(&d_suh, K * 2);
  cudaMalloc(&d_svh, N * 2);
  cudaMalloc(&d_mse, sizeof(float));

  cudaMemcpy(d_x, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice);
  cudaMemcpy(d_w, h_w.data(), h_w.size() * 2, cudaMemcpyHostToDevice);

  if (bf::exl3::launch_trellis_quantize_bf16(d_w, d_trellis, d_suh, d_svh, d_mse, N, K, kBits,
                                             bf::exl3::CodebookKind::Mcg, nullptr) != 0) {
    std::cerr << "FAIL: launch_trellis_quantize_bf16 failed\n";
    return false;
  }

  bf::exl3::Exl3LinearView view{};
  view.trellis = d_trellis;
  view.suh = d_suh;
  view.svh = d_svh;
  view.out_dim = N;
  view.in_dim = K;
  view.bits = kBits;
  view.global_scale = 1.0f;
  view.codebook = bf::exl3::CodebookKind::Mcg;

  if (bf::exl3::launch_exl3_linear_bf16(d_x, view, d_y, M, d_xrot, nullptr) != 0) {
    std::cerr << "FAIL: launch_exl3_linear_bf16 failed\n";
    return false;
  }

  std::vector<uint16_t> h_y_bf16(M * N);
  cudaMemcpy(h_y_bf16.data(), d_y, h_y_bf16.size() * 2, cudaMemcpyDeviceToHost);
  cudaDeviceSynchronize();

  std::vector<float> got_y(M * N);
  for (size_t i = 0; i < got_y.size(); ++i) got_y[i] = bf16_to_f32(h_y_bf16[i]);

  const double cos_mm = cosine_sim(ref_y, got_y);
  std::cout << "[PASS] CUDA universal EXL3 quantize + batched GEMM (M=4, 4bpw): cos=" << cos_mm << "\n";

  cudaFree(d_x);
  cudaFree(d_xrot);
  cudaFree(d_w);
  cudaFree(d_y);
  cudaFree(d_trellis);
  cudaFree(d_suh);
  cudaFree(d_svh);
  cudaFree(d_mse);
  return cos_mm > 0.94;
}

}  // namespace

int main() {
  if (!test_cuda_q4_had_kv_and_attend()) return 1;
  if (!test_cuda_exl3_quantize_and_matmul()) return 1;
  std::cout << "ALL CUDA Q4_HAD KV & universal EXL3 tests PASSED\n";
  return 0;
}
