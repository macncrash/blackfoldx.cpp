// Unit tests for portable RTX PRO 6000 / large-RAM workstation optimizations:
//   1. host_resources.hpp: GB10 vs RTX PRO 6000 vs mid-tier discrete hardware auto-tuning profiles
//   2. lm_head_pca.hpp: multi-threaded Randomized SVD + strict Cauchy-Schwarz certificate exactness
//      across BF16, W8A16, MXFP8, and NVFP4 formats (0.0000 ΔNLL, zero false certifications)
//   3. PrefixSnapshotStore: workstation multi-session high-entry LRU retention

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "blackfold/host_resources.hpp"
#include "blackfold/kv_prefix_cache.hpp"
#include "blackfold/lm_head_pca.hpp"
#include "blackfold/lora_loader.hpp"
#include "blackfold/prefix_snapshot.hpp"
#include "blackfold/steering.hpp"

#define CHECK(cond)                                                                      \
  do {                                                                                   \
    if (!(cond)) {                                                                       \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);               \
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

void test_host_resources_profiles() {
  constexpr size_t kMiB = size_t{1} << 20;
  constexpr size_t kGiB = size_t{1} << 30;

  // Live host detection sanity
  CHECK(bf::detect_host_ram_bytes() > 0);
  CHECK(bf::detect_cpu_threads() >= 1);

  // 1. DGX Spark (GB10): 48 SMs, 24 MiB L2, 128 GiB unified RAM, 20 Grace cores
  bf::GpuProfile gb10;
  gb10.cc_major = 12;
  gb10.cc_minor = 1;
  gb10.sm_count = 48;
  gb10.l2_bytes = static_cast<int>(24 * kMiB);
  gb10.vram_bytes = 128 * kGiB;
  gb10.integrated = true;

  CHECK(bf::auto_gdn_macro_chunks(gb10.l2_bytes) == 8);
  CHECK(bf::auto_prefill_chunk(gb10, 131072) == 2048);
  CHECK(bf::auto_prefill_chunk(gb10, 1024) == 1024);
  CHECK(bf::auto_qsa_ws_cap_bytes(gb10) == 128 * kMiB);
  CHECK(bf::auto_qsa_tc_ws_cap_bytes(gb10) == 256 * kMiB);
  size_t cache_bytes = 0, cache_entries = 0;
  bf::auto_prefix_cache_budget(128 * kGiB, gb10, cache_bytes, cache_entries);
  CHECK(cache_bytes == 2 * kGiB);
  CHECK(cache_entries == 8);
  CHECK(bf::auto_max_single_snapshot_bytes(cache_bytes, gb10.integrated) == 4 * kGiB);
  CHECK(bf::auto_upload_threads(20, gb10.integrated) == 10);

  // 2. RTX PRO 6000 Workstation: 188 SMs, 128 MiB L2, 96 GiB GDDR7, 256 GiB host RAM, 64 threads
  bf::GpuProfile pro6000;
  pro6000.cc_major = 12;
  pro6000.cc_minor = 0;
  pro6000.sm_count = 188;
  pro6000.l2_bytes = static_cast<int>(128 * kMiB);
  pro6000.vram_bytes = 96 * kGiB;
  pro6000.integrated = false;

  CHECK(bf::auto_gdn_macro_chunks(pro6000.l2_bytes) == 32);
  CHECK(bf::auto_prefill_chunk(pro6000, 262144) == 8192);
  CHECK(bf::auto_prefill_chunk(pro6000, 4096) == 4096);
  CHECK(bf::auto_qsa_ws_cap_bytes(pro6000) == 256 * kMiB);
  CHECK(bf::auto_qsa_tc_ws_cap_bytes(pro6000) == 512 * kMiB);
  bf::auto_prefix_cache_budget(256 * kGiB, pro6000, cache_bytes, cache_entries);
  CHECK(cache_bytes == 64 * kGiB);
  CHECK(cache_entries == 256);
  CHECK(bf::auto_max_single_snapshot_bytes(cache_bytes, pro6000.integrated) == 16 * kGiB);
  CHECK(bf::auto_upload_threads(64, pro6000.integrated) == 32);

  // 512 GiB host RAM still clamps safely at 64 GiB default budget
  bf::auto_prefix_cache_budget(512 * kGiB, pro6000, cache_bytes, cache_entries);
  CHECK(cache_bytes == 64 * kGiB);
  CHECK(cache_entries == 256);

  // 3. Mid-tier discrete GPU (e.g., 96 SMs, 64 MiB L2, 48 GiB VRAM, 128 GiB RAM, 32 threads)
  bf::GpuProfile mid;
  mid.cc_major = 9;
  mid.cc_minor = 0;
  mid.sm_count = 96;
  mid.l2_bytes = static_cast<int>(64 * kMiB);
  mid.vram_bytes = 48 * kGiB;
  mid.integrated = false;

  CHECK(bf::auto_gdn_macro_chunks(mid.l2_bytes) == 16);
  CHECK(bf::auto_prefill_chunk(mid, 65536) == 4096);
  bf::auto_prefix_cache_budget(128 * kGiB, mid, cache_bytes, cache_entries);
  CHECK(cache_bytes == 32 * kGiB);
  CHECK(cache_entries == 256);
  CHECK(bf::auto_upload_threads(32, mid.integrated) == 16);

  std::printf("PASS: test_host_resources_profiles\n");
}

template <typename RowFiller>
void verify_pca32_exactness(const char* label, int V, int D, RowFiller&& fill_row,
                            const std::vector<std::vector<float>>& queries,
                            bool expect_high_cert_rate) {
  bf::LmHeadPca32Host pca;
  std::string err;
  CHECK(bf::build_lm_head_pca32(V, D, /*num_threads=*/4, fill_row, pca, err));
  CHECK(pca.vocab == V);
  CHECK(pca.hidden == D);
  CHECK(pca.rank == bf::kLmPcaRank);
  CHECK(pca.u_f16.size() == static_cast<size_t>(V) * bf::kLmPcaRank);
  CHECK(pca.v_basis.size() == static_cast<size_t>(bf::kLmPcaRank) * D);
  CHECK(pca.r_norm.size() == static_cast<size_t>(V));

  // Verify V_basis orthonormality: V * V^T == I_32
  for (int i = 0; i < pca.rank; ++i) {
    for (int j = 0; j < pca.rank; ++j) {
      double dot = 0.0;
      for (int d = 0; d < D; ++d) {
        dot += static_cast<double>(pca.v_basis[static_cast<size_t>(i) * D + d]) *
               static_cast<double>(pca.v_basis[static_cast<size_t>(j) * D + d]);
      }
      const double target = (i == j) ? 1.0 : 0.0;
      CHECK(std::abs(dot - target) < 1e-4);
    }
  }

  constexpr int kTopCands = 128;
  constexpr int kOutM = 16;
  int certified_count = 0;
  std::vector<float> row(static_cast<size_t>(D));

  for (const auto& x : queries) {
    // 1. Verify strict Cauchy-Schwarz upper bound holds for EVERY SINGLE vocab row v!
    std::vector<float> c(static_cast<size_t>(pca.rank), 0.0f);
    double xn2 = 0.0, cn2 = 0.0;
    for (int d = 0; d < D; ++d) xn2 += static_cast<double>(x[static_cast<size_t>(d)]) * x[static_cast<size_t>(d)];
    for (int r = 0; r < pca.rank; ++r) {
      double dot = 0.0;
      for (int d = 0; d < D; ++d) {
        dot += static_cast<double>(pca.v_basis[static_cast<size_t>(r) * D + d]) *
               static_cast<double>(x[static_cast<size_t>(d)]);
      }
      c[static_cast<size_t>(r)] = static_cast<float>(dot);
      cn2 += dot * dot;
    }
    const float x_norm = static_cast<float>(std::sqrt(std::max(0.0, xn2)));
    const float c_norm = static_cast<float>(std::sqrt(std::max(0.0, cn2)));
    const float x_perp = static_cast<float>(std::sqrt(std::max(0.0, xn2 - cn2)));
    const float margin = pca.eps_u * c_norm + 1e-4f * x_norm;

    std::vector<std::pair<float, int32_t>> exact_all(static_cast<size_t>(V));
    for (int v = 0; v < V; ++v) {
      fill_row(v, row.data());
      double exact_dot = 0.0;
      for (int d = 0; d < D; ++d) {
        exact_dot += static_cast<double>(row[static_cast<size_t>(d)]) * x[static_cast<size_t>(d)];
      }
      exact_all[static_cast<size_t>(v)] = {static_cast<float>(exact_dot), v};

      float approx = 0.0f;
      const uint16_t* uv = pca.u_f16.data() + static_cast<size_t>(v) * pca.rank;
      for (int r = 0; r < pca.rank; ++r) {
        approx += bf::pca_detail::f16_to_f32(uv[r]) * c[static_cast<size_t>(r)];
      }
      const float ub = approx + pca.r_norm[static_cast<size_t>(v)] * x_perp + margin;
      CHECK(static_cast<float>(exact_dot) <= ub + 1e-4f);
    }

    std::sort(exact_all.begin(), exact_all.end(), [](const auto& a, const auto& b) {
      if (a.first != b.first) return a.first > b.first;
      return a.second < b.second;
    });

    // 2. Run certified top-M evaluation and verify ZERO false certifications (100% exact top-M!)
    const auto res = bf::eval_lm_head_pca32_cpu(pca, x.data(), kTopCands, kOutM, fill_row);
    if (res.certified) {
      ++certified_count;
      CHECK(static_cast<int>(res.top_ids.size()) == kOutM);
      for (int m = 0; m < kOutM; ++m) {
        CHECK(res.top_ids[static_cast<size_t>(m)] == exact_all[static_cast<size_t>(m)].second);
        CHECK(std::fabs(res.top_logits[static_cast<size_t>(m)] -
                        exact_all[static_cast<size_t>(m)].first) < 1e-4f);
      }
    }
  }

  if (expect_high_cert_rate) {
    CHECK(certified_count >= static_cast<int>(queries.size()) / 2);
  }
  std::printf("PASS: verify_pca32_exactness[%s] (certified %d/%zu, eps_u=%.2e)\n", label,
              certified_count, queries.size(), static_cast<double>(pca.eps_u));
}

void test_lm_head_pca32_all_formats() {
  constexpr int V = 2048;
  constexpr int D = 256;
  std::mt19937 rng(42);
  std::normal_distribution<float> nd(0.0f, 1.0f);

  // Build synthetic transformer-like lm_head: strong rank-24 subspace + small full-rank residual
  constexpr int kTrueRank = 24;
  std::vector<float> basis(static_cast<size_t>(kTrueRank) * D);
  for (float& v : basis) v = nd(rng) / std::sqrt(static_cast<float>(D));

  std::vector<uint16_t> w_bf16(static_cast<size_t>(V) * D);
  for (int v = 0; v < V; ++v) {
    std::vector<float> coeff(kTrueRank);
    for (int r = 0; r < kTrueRank; ++r) {
      // Decaying singular spectrum
      coeff[static_cast<size_t>(r)] = nd(rng) * (2.5f / (1.0f + 0.15f * static_cast<float>(r)));
    }
    for (int d = 0; d < D; ++d) {
      float acc = 0.0f;
      for (int r = 0; r < kTrueRank; ++r) {
        acc += coeff[static_cast<size_t>(r)] * basis[static_cast<size_t>(r) * D + d];
      }
      acc += 0.02f * nd(rng);
      w_bf16[static_cast<size_t>(v) * D + d] = f32_to_bf16(acc);
    }
  }

  // Generate 10 realistic queries (mostly aligned with principal subspace + small orthogonal noise)
  // plus 2 adversarial queries (high orthogonal noise -> tests safe fallback without false certs).
  std::vector<std::vector<float>> realistic_queries(10, std::vector<float>(D, 0.0f));
  for (int q = 0; q < 10; ++q) {
    for (int r = 0; r < kTrueRank; ++r) {
      const float a = nd(rng);
      for (int d = 0; d < D; ++d) {
        realistic_queries[static_cast<size_t>(q)][static_cast<size_t>(d)] +=
            a * basis[static_cast<size_t>(r) * D + d];
      }
    }
    for (int d = 0; d < D; ++d) {
      realistic_queries[static_cast<size_t>(q)][static_cast<size_t>(d)] += 0.01f * nd(rng);
    }
  }

  std::vector<std::vector<float>> adversarial_queries(4, std::vector<float>(D, 0.0f));
  for (int q = 0; q < 4; ++q) {
    for (int d = 0; d < D; ++d) {
      adversarial_queries[static_cast<size_t>(q)][static_cast<size_t>(d)] = nd(rng);
    }
  }

  // 1. BF16
  verify_pca32_exactness(
      "BF16", V, D,
      [&](int v, float* dst) { bf::dequant_row_bf16(w_bf16.data(), v, D, dst); },
      realistic_queries, true);
  verify_pca32_exactness(
      "BF16-adversarial", V, D,
      [&](int v, float* dst) { bf::dequant_row_bf16(w_bf16.data(), v, D, dst); },
      adversarial_queries, false);

  // 2. W8A16-from-BF16 (matches quantize_w8a16_kernel bit-for-bit)
  verify_pca32_exactness(
      "W8A16", V, D,
      [&](int v, float* dst) { bf::dequant_row_w8a16_from_bf16(w_bf16.data(), v, D, dst); },
      realistic_queries, true);

  // 3. MXFP8 synthetic weights (UE8M0 scale = 127 -> 1.0f, E4M3 codes)
  std::vector<uint8_t> w_mxfp8(static_cast<size_t>(V) * D);
  std::vector<uint8_t> s_mxfp8(static_cast<size_t>(V) * (D / 32), 127u);
  for (size_t i = 0; i < w_mxfp8.size(); ++i) {
    // Valid finite E4M3 byte (avoid exp=15,mant=7 NaN)
    uint8_t b = static_cast<uint8_t>(rng() & 0x7Fu);
    if ((b & 0x7Fu) == 0x7Fu) b = 0x7Eu;
    if (rng() & 1u) b |= 0x80u;
    w_mxfp8[i] = b;
  }
  verify_pca32_exactness(
      "MXFP8-random", V, D,
      [&](int v, float* dst) { bf::dequant_row_mxfp8(w_mxfp8.data(), s_mxfp8.data(), v, D, dst); },
      adversarial_queries, false);

  // 4. NVFP4 synthetic weights (packed E2M1 nibbles + E4M3 scales + global_scale)
  std::vector<uint8_t> w_nvfp4(static_cast<size_t>(V) * (D / 2));
  std::vector<uint8_t> s_nvfp4(static_cast<size_t>(V) * (D / 16), 0x38u);  // 1.0 in E4M3
  for (uint8_t& b : w_nvfp4) b = static_cast<uint8_t>(rng() & 0xFFu);
  verify_pca32_exactness(
      "NVFP4-random", V, D,
      [&](int v, float* dst) {
        bf::dequant_row_nvfp4(w_nvfp4.data(), s_nvfp4.data(), 0.25f, v, D, dst);
      },
      adversarial_queries, false);
}

void test_workstation_prefix_cache_multi_session() {
  bf::PrefixSnapshotOptions sopts;
  sopts.max_mem_entries = 256;
  sopts.max_mem_bytes = 64ull * 1024ull * 1024ull;  // 64 MiB test budget
  bf::PrefixSnapshotStore store(sopts);

  bf::SnapshotCompatKey compat;
  compat.num_layers = 40;
  compat.num_qsa_layers = 10;
  compat.num_gdn_layers = 30;
  compat.vocab_size = 248320;
  compat.model_fingerprint = 0x123456789ABCDEF0ULL;

  // Store 40 concurrent user session prefixes (old default of 8 entries would evict 32 of them!)
  constexpr int kSessions = 40;
  for (int s = 0; s < kSessions; ++s) {
    auto blob = std::make_shared<bf::PrefixStateBlob>();
    blob->tokens.resize(256);
    for (int i = 0; i < 256; ++i) blob->tokens[static_cast<size_t>(i)] = s * 10000 + i;
    blob->gdn_state.assign(4096, static_cast<uint8_t>(s & 0xFF));
    blob->qsa_kv.assign(8192, static_cast<uint8_t>((s + 1) & 0xFF));
    store.put_memory(compat, std::move(blob));
  }

  const auto st = store.stats();
  CHECK(st.mem_entries == kSessions);

  // Verify ALL 40 sessions hit with exact prefix match
  for (int s = 0; s < kSessions; ++s) {
    std::vector<int32_t> prompt(300);
    for (int i = 0; i < 256; ++i) prompt[static_cast<size_t>(i)] = s * 10000 + i;
    for (int i = 256; i < 300; ++i) prompt[static_cast<size_t>(i)] = 999000 + i;

    bf::PrefixSnapshotStore::RestoredView view;
    CHECK(store.find_longest_match(compat, prompt.data(), static_cast<int32_t>(prompt.size()), 64,
                                   view, /*allow_exact_len=*/false));
    CHECK(view.matched_tokens == 256);
    CHECK(!view.from_disk);
    CHECK(view.gdn_state.size() == 4096);
    CHECK(view.gdn_state[0] == static_cast<uint8_t>(s & 0xFF));
  }

  std::printf("PASS: test_workstation_prefix_cache_multi_session (%d concurrent sessions retained)\n",
              kSessions);
}

void test_kv_checkpoint_slots_and_lora_loader() {
  constexpr size_t kGiB = size_t{1} << 30;
  CHECK(bf::auto_kv_checkpoint_slots(256 * kGiB) == 32);
  CHECK(bf::auto_kv_checkpoint_slots(128 * kGiB) == 16);
  CHECK(bf::auto_kv_checkpoint_slots(32 * kGiB) == 8);

  bf::KvPrefixTracker<int> tracker;
  CHECK(tracker.max_checkpoints() == 4);
  tracker.set_max_checkpoints(16);
  CHECK(tracker.max_checkpoints() == 16);
  std::vector<int32_t> seq(64);
  for (int i = 0; i < 64; ++i) seq[static_cast<size_t>(i)] = 1000 + i;
  tracker.set_live(seq.data(), seq.size(), /*drafter_valid=*/true);
  for (int i = 0; i < 16; ++i) {
    const size_t pos = static_cast<size_t>((i + 1) * 3);
    const uint32_t slot = tracker.choose_checkpoint_slot(pos);
    CHECK(slot == static_cast<uint32_t>(i));
    auto& ckpt = tracker.upsert_checkpoint(slot, pos, /*drafter_valid=*/true);
    ckpt.payload = i + 10;
  }
  // Verify deep checkpoint match along the prefix without eviction of all 16 slots
  for (int i = 0; i < 16; ++i) {
    const size_t pos = static_cast<size_t>((i + 1) * 3);
    std::vector<int32_t> q(seq.begin(), seq.begin() + static_cast<std::ptrdiff_t>(pos));
    q.push_back(999999);
    auto m = tracker.match(q.data(), q.size());
    CHECK(m.kind == bf::KvPrefixMatch::Kind::Checkpoint);
    CHECK(m.resume_pos == pos);
    CHECK(m.checkpoint_slot == static_cast<uint32_t>(i));
  }

  // Test PEFT LoRA config parsing + key matching + dtype conversion
  const std::string tmp_dir = "/tmp/blackfold_lora_loader_test";
  std::filesystem::create_directories(tmp_dir);
  {
    std::ofstream ofs(tmp_dir + "/adapter_config.json");
    ofs << "{\n  \"peft_type\": \"LORA\",\n  \"r\": 16,\n  \"lora_alpha\": 32,\n  \"target_modules\": [\"q_proj\", \"v_proj\"]\n}\n";
  }
  bf::PeftLoraConfig lcfg;
  std::string err;
  CHECK(bf::load_peft_lora_config(tmp_dir, lcfg, err));
  CHECK(lcfg.rank == 16);
  CHECK(std::fabs(lcfg.lora_alpha - 32.0f) < 1e-6f);
  CHECK(std::fabs(lcfg.scale() - 2.0f) < 1e-6f);

  std::set<std::string> fake_keys = {
      "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_A.weight",
      "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_B.weight",
      "model.layers.1.linear_attn.in_proj_qkv.lora_A.default.weight",
      "model.layers.1.linear_attn.in_proj_qkv.lora_B.default.weight",
  };
  std::string ka, kb;
  CHECK(bf::find_peft_lora_pair([&](std::string_view k) { return fake_keys.count(std::string(k)) > 0; },
                                "layers.0.self_attn.q_proj", ka, kb));
  CHECK(ka.find("q_proj.lora_A.weight") != std::string::npos);
  CHECK(bf::find_peft_lora_pair([&](std::string_view k) { return fake_keys.count(std::string(k)) > 0; },
                                "layers.1.linear_attn.in_proj_qkv", ka, kb));
  CHECK(kb.find("in_proj_qkv.lora_B.default.weight") != std::string::npos);
  CHECK(!bf::find_peft_lora_pair([&](std::string_view k) { return fake_keys.count(std::string(k)) > 0; },
                                 "layers.2.self_attn.o_proj", ka, kb));

  // FP16(1.5) = 0x3E00 -> BF16(1.5) = 0x3FC0
  CHECK(bf::lora_f16_to_bf16(0x3E00u) == 0x3FC0u);
  CHECK(bf::lora_f32_to_bf16(-2.0f) == 0xC000u);

  // Zero-copy steering alias spec parsing (ALIAS or ALIAS=SCALE)
  bf::SteeringAliasSpec sa;
  CHECK(bf::parse_steering_alias_spec("Qwen4-steered", sa));
  CHECK(sa.alias == "Qwen4-steered" && std::fabs(sa.scale - 1.0f) < 1e-6f);
  CHECK(bf::parse_steering_alias_spec("DSV4.1-weightless=1.75", sa));
  CHECK(sa.alias == "DSV4.1-weightless" && std::fabs(sa.scale - 1.75f) < 1e-6f);
  CHECK(bf::parse_steering_alias_spec("llama:3=-0.5", sa));
  CHECK(sa.alias == "llama:3" && std::fabs(sa.scale - (-0.5f)) < 1e-6f);
  CHECK(bf::parse_steering_alias_spec("llama:3", sa));
  CHECK(sa.alias == "llama:3" && std::fabs(sa.scale - 1.0f) < 1e-6f);
  CHECK(!bf::parse_steering_alias_spec("", sa));
  CHECK(!bf::parse_steering_alias_spec("=1.0", sa));
  CHECK(!bf::parse_steering_alias_spec("alias=nan", sa));
  CHECK(!bf::parse_steering_alias_spec("alias=inf", sa));
  CHECK(!bf::parse_steering_alias_spec("alias=0", sa));
  CHECK(!bf::parse_steering_alias_spec("alias=1e999", sa));
  CHECK(!bf::parse_steering_alias_spec("alias=0x1p2", sa));
  std::printf("PASS: test_kv_checkpoint_slots_and_lora_loader\n");
}

}  // namespace

int main() {
  test_host_resources_profiles();
  test_lm_head_pca32_all_formats();
  test_workstation_prefix_cache_multi_session();
  test_kv_checkpoint_slots_and_lora_loader();
  std::printf("ALL PRO6000 WORKSTATION OPTIMIZATION TESTS PASSED!\n");
  return 0;
}
