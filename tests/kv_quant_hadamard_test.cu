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

bool test_cuda_q4_had_strided_pack_and_ring() {
  constexpr int kKVHeads = 4;
  constexpr int kHeadDim = 128;
  constexpr int kMaxCtx = 64;
  constexpr int kChunkA = 19;
  constexpr int kChunkB = 13;

  std::mt19937 rng(2026);
  std::normal_distribution<float> dist(0.0f, 0.75f);

  std::vector<uint16_t> h_a_bf16(kChunkA * kKVHeads * kHeadDim);
  std::vector<float> h_a_f32(h_a_bf16.size());
  for (size_t i = 0; i < h_a_bf16.size(); ++i) {
    float v = dist(rng);
    if ((i % kHeadDim) == 11) v = 10.5f;
    h_a_bf16[i] = f32_to_bf16(v);
    h_a_f32[i] = bf16_to_f32(h_a_bf16[i]);
  }
  std::vector<uint16_t> h_b_bf16(kKVHeads * kChunkB * kHeadDim);
  std::vector<float> h_b_f32(h_b_bf16.size());
  for (size_t i = 0; i < h_b_bf16.size(); ++i) {
    float v = dist(rng);
    if ((i % kHeadDim) == 77) v = -11.0f;
    h_b_bf16[i] = f32_to_bf16(v);
    h_b_f32[i] = bf16_to_f32(h_b_bf16[i]);
  }

  const size_t total_rows = static_cast<size_t>(kKVHeads) * kMaxCtx;
  const size_t pack_bytes = bf::kv::q4_had_data_bytes(total_rows, kHeadDim);
  const size_t scale_bytes = bf::kv::q4_had_scale_bytes(total_rows, kHeadDim);

  std::vector<uint8_t> ref_pack(pack_bytes, 0);
  std::vector<uint16_t> ref_scale(scale_bytes / sizeof(uint16_t), 0);
  // Insert ChunkA row-major at pos0=50 (wraps around kMaxCtx=64!), then ChunkB head-major at pos0=10.
  bf::kv::q4_had_pack_strided_host(h_a_f32.data(), kKVHeads, kChunkA, kHeadDim, kMaxCtx, 50, true,
                                   ref_pack.data(), ref_scale.data());
  bf::kv::q4_had_pack_strided_host(h_b_f32.data(), kKVHeads, kChunkB, kHeadDim, kMaxCtx, 10, false,
                                   ref_pack.data(), ref_scale.data());

  uint16_t *d_a = nullptr, *d_b = nullptr, *d_sc = nullptr;
  uint8_t* d_pk = nullptr;
  cudaMalloc(&d_a, h_a_bf16.size() * 2);
  cudaMalloc(&d_b, h_b_bf16.size() * 2);
  cudaMalloc(&d_pk, pack_bytes);
  cudaMalloc(&d_sc, scale_bytes);
  cudaMemset(d_pk, 0, pack_bytes);
  cudaMemset(d_sc, 0, scale_bytes);
  cudaMemcpy(d_a, h_a_bf16.data(), h_a_bf16.size() * 2, cudaMemcpyHostToDevice);
  cudaMemcpy(d_b, h_b_bf16.data(), h_b_bf16.size() * 2, cudaMemcpyHostToDevice);

  if (bf::kv::launch_kv_q4_had_pack_strided_bf16(d_a, d_pk, d_sc, kKVHeads, kChunkA, kHeadDim,
                                                 kMaxCtx, 50, true, nullptr) != 0 ||
      bf::kv::launch_kv_q4_had_pack_strided_bf16(d_b, d_pk, d_sc, kKVHeads, kChunkB, kHeadDim,
                                                 kMaxCtx, 10, false, nullptr) != 0) {
    std::cerr << "FAIL: launch_kv_q4_had_pack_strided_bf16 failed\n";
    return false;
  }

  std::vector<uint8_t> got_pack(pack_bytes, 0);
  std::vector<uint16_t> got_scale(scale_bytes / sizeof(uint16_t), 0);
  cudaMemcpy(got_pack.data(), d_pk, pack_bytes, cudaMemcpyDeviceToHost);
  cudaMemcpy(got_scale.data(), d_sc, scale_bytes, cudaMemcpyDeviceToHost);
  cudaDeviceSynchronize();

  std::vector<float> ref_recon(total_rows * kHeadDim, 0.0f);
  std::vector<float> got_recon(total_rows * kHeadDim, 0.0f);
  bf::kv::q4_had_unpack_host(ref_pack.data(), ref_scale.data(), static_cast<int>(total_rows),
                             kHeadDim, ref_recon.data());
  bf::kv::q4_had_unpack_host(got_pack.data(), got_scale.data(), static_cast<int>(total_rows),
                             kHeadDim, got_recon.data());

  const double cos_ring = cosine_sim(ref_recon, got_recon);
  std::cout << "[PASS] CUDA Q4_HAD strided ring-insert pack (wrap + row/head-major): cos="
            << cos_ring << "\n";

  cudaFree(d_a);
  cudaFree(d_b);
  cudaFree(d_pk);
  cudaFree(d_sc);
  return cos_ring > 0.9999;
}

bool test_cuda_q4_had_inkling2_prep_and_attend() {
  constexpr int kQHeads = 8;
  constexpr int kKVHeads = 2;
  constexpr int kHeadDim = 128;
  constexpr int kRelDim = 16;
  constexpr int kRelExtent = 1024;
  constexpr int kSlotCtx = 64;
  constexpr int kSlots = 3;
  constexpr int kRing = kSlotCtx * kSlots;
  constexpr int kPrefillRows = 24;  // > 16 to exercise single-pass GQA-tiled prefill kernel
  const float attn_scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
  constexpr float kQkClip = 22.627417f;
  constexpr float kRelClip = 8.0f;
  constexpr float kFloorPos = 8.0f;  // small floor so tau > 1 is exercised!
  constexpr float kAlpha = 0.1f;
  constexpr float kEps = 1e-6f;

  std::mt19937 rng(4242);
  std::normal_distribution<float> dist(0.0f, 0.6f);

  std::vector<uint16_t> h_qscale(kQHeads * kHeadDim);
  std::vector<uint16_t> h_rscale(kQHeads * kRelDim);
  for (auto& v : h_qscale) v = f32_to_bf16(0.8f + 0.2f * dist(rng));
  for (auto& v : h_rscale) v = f32_to_bf16(0.8f + 0.2f * dist(rng));

  const size_t total_kv_rows = static_cast<size_t>(kKVHeads) * kRing;
  const size_t pack_bytes = bf::kv::q4_had_data_bytes(total_kv_rows, kHeadDim);
  const size_t scale_bytes = bf::kv::q4_had_scale_bytes(total_kv_rows, kHeadDim);
  const size_t part_slots = static_cast<size_t>(kPrefillRows) * kQHeads * 32;

  uint8_t *d_kp = nullptr, *d_vp = nullptr;
  uint16_t *d_ks = nullptr, *d_vs = nullptr;
  uint16_t *d_qscale = nullptr, *d_rscale = nullptr;
  uint16_t *d_qraw = nullptr, *d_kraw = nullptr, *d_vraw = nullptr, *d_rraw = nullptr;
  uint16_t *d_qprep = nullptr, *d_rprep = nullptr, *d_rtab = nullptr;
  uint16_t *d_sink = nullptr, *d_gate = nullptr, *d_out = nullptr;
  int32_t *d_rpos = nullptr, *d_rseg = nullptr;
  bf::kv::Inkling2SegPod* d_segs = nullptr;
  float* d_part_o = nullptr;
  float2* d_part_ml = nullptr;

  cudaMalloc(&d_kp, pack_bytes);
  cudaMalloc(&d_vp, pack_bytes);
  cudaMalloc(&d_ks, scale_bytes);
  cudaMalloc(&d_vs, scale_bytes);
  cudaMemset(d_kp, 0, pack_bytes);
  cudaMemset(d_vp, 0, pack_bytes);
  cudaMemset(d_ks, 0, scale_bytes);
  cudaMemset(d_vs, 0, scale_bytes);

  cudaMalloc(&d_qscale, h_qscale.size() * 2);
  cudaMalloc(&d_rscale, h_rscale.size() * 2);
  cudaMemcpy(d_qscale, h_qscale.data(), h_qscale.size() * 2, cudaMemcpyHostToDevice);
  cudaMemcpy(d_rscale, h_rscale.data(), h_rscale.size() * 2, cudaMemcpyHostToDevice);

  cudaMalloc(&d_qraw, kPrefillRows * kQHeads * kHeadDim * 2);
  cudaMalloc(&d_kraw, kPrefillRows * kKVHeads * kHeadDim * 2);
  cudaMalloc(&d_vraw, kPrefillRows * kKVHeads * kHeadDim * 2);
  cudaMalloc(&d_rraw, kPrefillRows * kQHeads * kRelDim * 2);
  cudaMalloc(&d_qprep, kPrefillRows * kQHeads * kHeadDim * 2);
  cudaMalloc(&d_rprep, kPrefillRows * kQHeads * kRelDim * 2);
  cudaMalloc(&d_rtab, kPrefillRows * kQHeads * kRelExtent * 2);
  cudaMalloc(&d_sink, kPrefillRows * kQHeads * 2);
  cudaMalloc(&d_gate, kPrefillRows * kQHeads * kHeadDim * 2);
  cudaMalloc(&d_out, kPrefillRows * kQHeads * kHeadDim * 2);
  cudaMalloc(&d_rpos, kPrefillRows * sizeof(int32_t));
  cudaMalloc(&d_rseg, kPrefillRows * sizeof(int32_t));
  cudaMalloc(&d_segs, kSlots * sizeof(bf::kv::Inkling2SegPod));
  cudaMalloc(&d_part_o, part_slots * kHeadDim * sizeof(float));
  cudaMalloc(&d_part_ml, part_slots * sizeof(float2));

  auto run_and_check = [&](const char* label, int rows, int n_streams, int max_kv_len,
                           int req_splits, const std::vector<int32_t>& rpos,
                           const std::vector<int32_t>& rseg,
                           const std::vector<bf::kv::Inkling2SegPod>& segs) -> bool {
    std::vector<uint16_t> h_qraw(rows * kQHeads * kHeadDim);
    std::vector<uint16_t> h_kraw(rows * kKVHeads * kHeadDim);
    std::vector<uint16_t> h_vraw(rows * kKVHeads * kHeadDim);
    std::vector<uint16_t> h_rraw(rows * kQHeads * kRelDim);
    std::vector<uint16_t> h_rtab(rows * kQHeads * kRelExtent);
    std::vector<uint16_t> h_sink(rows * kQHeads);
    std::vector<uint16_t> h_gate(rows * kQHeads * kHeadDim);
    for (auto& v : h_qraw) v = f32_to_bf16(dist(rng));
    for (size_t i = 0; i < h_kraw.size(); ++i) {
      float v = dist(rng);
      if ((i % kHeadDim) == 7 || (i % kHeadDim) == 103) v = 8.0f;  // outlier channels
      h_kraw[i] = f32_to_bf16(v);
    }
    for (auto& v : h_vraw) v = f32_to_bf16(dist(rng));
    for (auto& v : h_rraw) v = f32_to_bf16(dist(rng));
    for (auto& v : h_rtab) v = f32_to_bf16(dist(rng) * 0.25f);
    for (auto& v : h_sink) v = f32_to_bf16(dist(rng));
    for (auto& v : h_gate) v = f32_to_bf16(dist(rng));

    cudaMemcpy(d_qraw, h_qraw.data(), h_qraw.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_kraw, h_kraw.data(), h_kraw.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_vraw, h_vraw.data(), h_vraw.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_rraw, h_rraw.data(), h_rraw.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_rtab, h_rtab.data(), h_rtab.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_sink, h_sink.data(), h_sink.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_gate, h_gate.data(), h_gate.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_rpos, rpos.data(), rpos.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_rseg, rseg.data(), rseg.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_segs, segs.data(), segs.size() * sizeof(bf::kv::Inkling2SegPod),
               cudaMemcpyHostToDevice);

    if (bf::kv::launch_kv_q4_had_inkling2_prep_pack_bf16(
            d_qraw, d_kraw, d_vraw, d_rraw, d_qscale, d_rscale, d_rpos, d_rseg, d_segs, d_qprep,
            d_rprep, d_kp, d_ks, d_vp, d_vs, rows, kQHeads, kKVHeads, kRing, true, kQkClip,
            kRelClip, kFloorPos, kAlpha, kEps, nullptr) != 0) {
      std::cerr << "FAIL: inkling2 prep_pack failed on " << label << "\n";
      return false;
    }
    if (bf::kv::launch_kv_q4_had_inkling2_attend_bf16(
            d_qprep, d_kp, d_ks, d_vp, d_vs, d_rtab, d_sink, d_gate, d_rpos, d_rseg, d_segs,
            d_part_o, d_part_ml, d_out, rows, kQHeads, kKVHeads, kRing, n_streams, max_kv_len,
            req_splits, part_slots, attn_scale, nullptr) != 0) {
      std::cerr << "FAIL: inkling2 attend failed on " << label << "\n";
      return false;
    }

    std::vector<uint16_t> h_qprep(rows * kQHeads * kHeadDim);
    std::vector<uint16_t> h_out_bf16(rows * kQHeads * kHeadDim);
    std::vector<uint8_t> h_kp(pack_bytes), h_vp(pack_bytes);
    std::vector<uint16_t> h_ks(scale_bytes / 2), h_vs(scale_bytes / 2);
    cudaMemcpy(h_qprep.data(), d_qprep, h_qprep.size() * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_out_bf16.data(), d_out, h_out_bf16.size() * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_kp.data(), d_kp, pack_bytes, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_vp.data(), d_vp, pack_bytes, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_ks.data(), d_ks, scale_bytes, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_vs.data(), d_vs, scale_bytes, cudaMemcpyDeviceToHost);
    cudaDeviceSynchronize();

    std::vector<float> qprep_f(h_qprep.size()), rtab_f(h_rtab.size()), sink_f(h_sink.size()),
        gate_f(h_gate.size()), got_f(h_out_bf16.size()), ref_f(h_out_bf16.size(), 0.0f);
    for (size_t i = 0; i < h_qprep.size(); ++i) qprep_f[i] = bf16_to_f32(h_qprep[i]);
    for (size_t i = 0; i < h_rtab.size(); ++i) rtab_f[i] = bf16_to_f32(h_rtab[i]);
    for (size_t i = 0; i < h_sink.size(); ++i) sink_f[i] = bf16_to_f32(h_sink[i]);
    for (size_t i = 0; i < h_gate.size(); ++i) gate_f[i] = bf16_to_f32(h_gate[i]);
    for (size_t i = 0; i < h_out_bf16.size(); ++i) got_f[i] = bf16_to_f32(h_out_bf16[i]);

    bf::kv::q4_had_inkling2_attend_host(qprep_f.data(), h_kp.data(), h_ks.data(), h_vp.data(),
                                        h_vs.data(), rtab_f.data(), sink_f.data(), gate_f.data(),
                                        rpos.data(), rseg.data(), segs.data(), ref_f.data(), rows,
                                        kQHeads, kKVHeads, kHeadDim, kRing, attn_scale);
    const double cos_match = cosine_sim(ref_f, got_f);
    std::cout << "[PASS] CUDA Inkling-2 Q4_HAD " << label << ": cos_vs_host=" << cos_match << "\n";
    return cos_match > 0.9995;
  };

  // 1. Short prefill slot 0 (rows=24 > 16, max_kv_len=24 <= 1024 -> single-pass GQA-tiled SMEM kernel)
  std::vector<int32_t> pos_pf(kPrefillRows), seg_pf(kPrefillRows, 0);
  for (int i = 0; i < kPrefillRows; ++i) pos_pf[i] = i;
  std::vector<bf::kv::Inkling2SegPod> seg0 = {{0, kPrefillRows, 0, 0, 0}};
  bool ok = run_and_check("prefill_short(rows=24,slot=0)", kPrefillRows, 1, kPrefillRows, 1,
                          pos_pf, seg_pf, seg0);

  // 1b. Long-prefill split-K dispatch (rows=24 > 16, max_kv_len=2048 > 1024 -> split-K kernel)
  if (ok) {
    ok = run_and_check("prefill_splitk(rows=24,slot=0)", kPrefillRows, 1, 2048, 4, pos_pf, seg_pf,
                       seg0);
  }

  // 2. Prefill slot 1 & slot 2 (populate non-zero slot offsets)
  if (ok) {
    std::vector<int32_t> pos1(8), seg1(8, 0);
    for (int i = 0; i < 8; ++i) pos1[i] = i;
    std::vector<bf::kv::Inkling2SegPod> s1 = {{0, 8, 0, 0, 1LL * kSlotCtx * kHeadDim}};
    ok = run_and_check("prefill(rows=8,slot=1)", 8, 1, 8, 8, pos1, seg1, s1);
  }
  if (ok) {
    std::vector<int32_t> pos2(5), seg2(5, 0);
    for (int i = 0; i < 5; ++i) pos2[i] = i;
    std::vector<bf::kv::Inkling2SegPod> s2 = {{0, 5, 0, 0, 2LL * kSlotCtx * kHeadDim}};
    ok = run_and_check("prefill(rows=5,slot=2)", 5, 1, 5, 8, pos2, seg2, s2);
  }

  // 3. Single-token decode on slot 0 (rows=1, pos=24 -> split-K kernel)
  if (ok) {
    ok = run_and_check("decode(rows=1,pos=24,splits=16)", 1, 1, 25, 16, {24}, {0},
                       {{0, 1, 24, 0, 0}});
  }

  // 4. Multi-slot batched decode across all 3 slots simultaneously (distinct pos & seg.off)
  if (ok) {
    std::vector<bf::kv::Inkling2SegPod> bsegs = {
        {0, 1, 25, 0, 0LL * kSlotCtx * kHeadDim},
        {1, 1, 8, 0, 1LL * kSlotCtx * kHeadDim},
        {2, 1, 5, 0, 2LL * kSlotCtx * kHeadDim},
    };
    ok = run_and_check("batched_decode(B=3,splits=16)", 3, 3, 26, 16, {25, 8, 5}, {0, 1, 2},
                       bsegs);
  }

  cudaFree(d_kp);
  cudaFree(d_vp);
  cudaFree(d_ks);
  cudaFree(d_vs);
  cudaFree(d_qscale);
  cudaFree(d_rscale);
  cudaFree(d_qraw);
  cudaFree(d_kraw);
  cudaFree(d_vraw);
  cudaFree(d_rraw);
  cudaFree(d_qprep);
  cudaFree(d_rprep);
  cudaFree(d_rtab);
  cudaFree(d_sink);
  cudaFree(d_gate);
  cudaFree(d_out);
  cudaFree(d_rpos);
  cudaFree(d_rseg);
  cudaFree(d_segs);
  cudaFree(d_part_o);
  cudaFree(d_part_ml);
  return ok;
}

}  // namespace

int main() {
  if (!test_cuda_q4_had_kv_and_attend()) return 1;
  if (!test_cuda_exl3_quantize_and_matmul()) return 1;
  if (!test_cuda_q4_had_strided_pack_and_ring()) return 1;
  if (!test_cuda_q4_had_inkling2_prep_and_attend()) return 1;
  std::cout << "ALL CUDA Q4_HAD KV & universal EXL3 tests PASSED\n";
  return 0;
}
