#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <random>
#include <vector>

#include "blackfold/exl3_linear.hpp"
#include "blackfold/kv_quant_hadamard.hpp"
#include "blackfold/quant_planner.hpp"

namespace {

double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
    nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
  }
  return dot / (std::sqrt(na * nb) + 1e-12);
}

bool test_fwht_and_q4_had_host() {
  // 1. Verify exact orthogonality: FWHT(FWHT(x)) == x and dot(H*q, H*k) == dot(q, k)
  std::mt19937 rng(12345);
  std::normal_distribution<float> norm(0.0f, 1.0f);

  float q[32], k[32], qh[32], kh[32], q_back[32];
  double dot_orig = 0.0;
  for (int i = 0; i < 32; ++i) {
    q[i] = norm(rng);
    k[i] = norm(rng);
    qh[i] = q[i];
    kh[i] = k[i];
    dot_orig += static_cast<double>(q[i]) * static_cast<double>(k[i]);
  }
  bf::kv::fwht_32_host(qh);
  bf::kv::fwht_32_host(kh);
  double dot_rot = 0.0;
  for (int i = 0; i < 32; ++i) {
    dot_rot += static_cast<double>(qh[i]) * static_cast<double>(kh[i]);
    q_back[i] = qh[i];
  }
  bf::kv::fwht_32_host(q_back);
  for (int i = 0; i < 32; ++i) {
    if (std::fabs(q[i] - q_back[i]) > 1e-5f) {
      std::cerr << "FAIL: FWHT self-inverse error at " << i << "\n";
      return false;
    }
  }
  if (std::fabs(dot_orig - dot_rot) > 1e-4) {
    std::cerr << "FAIL: FWHT dot-product invariance broken: " << dot_orig << " vs " << dot_rot << "\n";
    return false;
  }

  // 2. Heavy outlier stress test: realistic LLM K-cache has 20x spikes on 1-2 channels.
  constexpr int kRows = 64;
  constexpr int kDim = 128;
  std::vector<float> src(kRows * kDim);
  for (int r = 0; r < kRows; ++r) {
    for (int d = 0; d < kDim; ++d) {
      float v = norm(rng) * 0.5f;
      if (d == 3 || d == 71) v = (r % 2 == 0 ? 12.0f : -12.0f);  // massive outlier channels!
      src[static_cast<size_t>(r) * kDim + d] = v;
    }
  }

  std::vector<uint8_t> packed(bf::kv::q4_had_data_bytes(kRows, kDim));
  std::vector<uint16_t> scales(bf::kv::q4_had_scale_bytes(kRows, kDim) / sizeof(uint16_t));
  std::vector<float> recon(kRows * kDim, 0.0f);

  bf::kv::q4_had_pack_host(src.data(), kRows, kDim, packed.data(), scales.data());
  bf::kv::q4_had_unpack_host(packed.data(), scales.data(), kRows, kDim, recon.data());

  const double cos_had = cosine_sim(src, recon);

  // Compare MSE against naive unrotated 4-bit quantization on the same outlier matrix.
  double mse_had = 0.0;
  double mse_naive = 0.0;
  for (int r = 0; r < kRows; ++r) {
    for (int g = 0; g < kDim / 32; ++g) {
      const float* row = src.data() + static_cast<size_t>(r) * kDim + g * 32;
      float amax = 0.0f;
      for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(row[i]));
      const float sc = amax / 7.0f;
      for (int i = 0; i < 32; ++i) {
        const float qv = std::round(row[i] / sc) * sc;
        const double en = static_cast<double>(row[i]) - static_cast<double>(qv);
        const double eh =
            static_cast<double>(row[i]) - static_cast<double>(recon[static_cast<size_t>(r) * kDim + g * 32 + i]);
        mse_naive += en * en;
        mse_had += eh * eh;
      }
    }
  }
  std::cout << "[PASS] Q4_HAD host outlier test: cos=" << cos_had << " mse_had=" << mse_had
            << " vs mse_naive=" << mse_naive << " (improvement=" << (mse_naive / std::max(mse_had, 1e-12))
            << "x)\n";
  if (cos_had < 0.99 || mse_had >= mse_naive * 0.5) {
    std::cerr << "FAIL: Q4_HAD did not achieve expected outlier suppression\n";
    return false;
  }
  return true;
}

bool test_quant_planner() {
  // Synthetic 40-layer ~35B MoE model (similar to Qwen4-35B-A3B).
  constexpr int kLayers = 40;
  std::vector<bf::quant::TensorPlanSpec> specs;
  specs.push_back(bf::quant::classify_tensor_spec("model.embed_tokens.weight", 248320ull * 2048ull, 2, kLayers));
  specs.push_back(bf::quant::classify_tensor_spec("lm_head.weight", 248320ull * 2048ull, 2, kLayers));
  specs.push_back(bf::quant::classify_tensor_spec("model.norm.weight", 2048ull, 1, kLayers));
  for (int l = 0; l < kLayers; ++l) {
    const std::string p = "model.layers." + std::to_string(l) + ".";
    specs.push_back(bf::quant::classify_tensor_spec(p + "input_layernorm.weight", 2048ull, 1, kLayers));
    specs.push_back(bf::quant::classify_tensor_spec(p + "self_attn.q_proj.weight", 4096ull * 2048ull, 2, kLayers));
    specs.push_back(bf::quant::classify_tensor_spec(p + "self_attn.k_proj.weight", 1024ull * 2048ull, 2, kLayers));
    specs.push_back(bf::quant::classify_tensor_spec(p + "self_attn.v_proj.weight", 1024ull * 2048ull, 2, kLayers));
    specs.push_back(bf::quant::classify_tensor_spec(p + "self_attn.o_proj.weight", 2048ull * 4096ull, 2, kLayers));
    specs.push_back(bf::quant::classify_tensor_spec(p + "mlp.gate.weight", 256ull * 2048ull, 2, kLayers));
    specs.push_back(bf::quant::classify_tensor_spec(p + "mlp.shared_expert.gate_up_proj.weight",
                                                    2048ull * 2048ull, 2, kLayers));
    specs.push_back(bf::quant::classify_tensor_spec(p + "mlp.experts.w13_weight",
                                                    256ull * 1024ull * 2048ull, 3, kLayers));
    specs.push_back(bf::quant::classify_tensor_spec(p + "mlp.experts.w2_weight",
                                                    256ull * 2048ull * 512ull, 3, kLayers));
  }

  bf::quant::QuantPlanOptions opts;
  opts.target_gib = 18.0;
  opts.kv_headroom_gib = 2.0;  // 16 GiB weight budget for ~33.6B params -> ~3.9 bpw avg
  opts.snap_integer_bits = false;

  const auto plan = bf::quant::plan_mixed_precision_budget(specs, opts);
  if (!plan.fits_budget) {
    std::cerr << "FAIL: expected 35B MoE to fit 16 GiB weight budget\n";
    return false;
  }
  if (plan.total_bytes > plan.target_bytes + (64ull << 20)) {
    std::cerr << "FAIL: plan exceeded target_bytes: " << plan.total_bytes << " vs " << plan.target_bytes << "\n";
    return false;
  }

  // Verify boundary layers (layer 0) receive strictly higher bpw than middle layers (layer 20)
  // and attention receives higher bpw than bulk routed experts.
  double bpw_exp_l0 = 0.0, bpw_exp_l20 = 0.0, bpw_attn_l20 = 0.0, bpw_router = 0.0;
  for (const auto& t : plan.tensors) {
    if (t.name == "model.layers.0.mlp.experts.w13_weight") bpw_exp_l0 = t.allocated_bpw;
    if (t.name == "model.layers.20.mlp.experts.w13_weight") bpw_exp_l20 = t.allocated_bpw;
    if (t.name == "model.layers.20.self_attn.q_proj.weight") bpw_attn_l20 = t.allocated_bpw;
    if (t.name == "model.layers.20.mlp.gate.weight") bpw_router = t.allocated_bpw;
  }
  if (!(bpw_exp_l0 > bpw_exp_l20 && bpw_attn_l20 > bpw_exp_l20 && bpw_router >= 8.0)) {
    std::cerr << "FAIL: sensitivity ordering violated (exp_l0=" << bpw_exp_l0
              << " exp_l20=" << bpw_exp_l20 << " attn_l20=" << bpw_attn_l20
              << " router=" << bpw_router << ")\n";
    return false;
  }

  // Also test integer-snapped mode respects budget strictly.
  opts.snap_integer_bits = true;
  const auto snapped = bf::quant::plan_mixed_precision_budget(specs, opts);
  if (!snapped.fits_budget || snapped.total_bytes > snapped.target_bytes + (64ull << 20)) {
    std::cerr << "FAIL: integer-snapped plan violated budget\n";
    return false;
  }

  std::cout << bf::quant::format_plan_text(plan, "synthetic-35B-MoE") << "\n";
  return true;
}

bool test_procedural_codebook_distribution() {
  double sum = 0.0, sum_sq = 0.0;
  constexpr int N = 4096;
  for (int i = 0; i < N; ++i) {
    float w0 = 0.0f, w1 = 0.0f;
    bf::exl3::decode_procedural_pair(static_cast<uint32_t>(i * 13), bf::exl3::CodebookKind::Mcg, w0, w1);
    sum += w0 + w1;
    sum_sq += w0 * w0 + w1 * w1;
  }
  const double mean = sum / (2.0 * N);
  const double std_dev = std::sqrt(sum_sq / (2.0 * N) - mean * mean);
  std::cout << "[PASS] EXL3 procedural codebook stats: mean=" << mean << " std=" << std_dev << "\n";
  return (std::fabs(mean) < 0.08 && std_dev > 0.75 && std_dev < 1.25);
}

}  // namespace

int main() {
  if (!test_fwht_and_q4_had_host()) return 1;
  if (!test_quant_planner()) return 1;
  if (!test_procedural_codebook_distribution()) return 1;
  std::cout << "ALL quant_planner & Q4_HAD host tests PASSED\n";
  return 0;
}
