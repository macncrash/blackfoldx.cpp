#include "blackfold/mem_planner.hpp"

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <unistd.h>

namespace {

constexpr uint64_t kKiB = 1024ULL;
constexpr uint64_t kMiB = 1024ULL * 1024ULL;
constexpr uint64_t kGiB = 1024ULL * 1024ULL * 1024ULL;

struct TempDir {
  std::filesystem::path path;
  explicit TempDir(const std::string& tag) {
    std::ostringstream oss;
    oss << "bf_mem_planner_test_" << tag << "_" << static_cast<long>(::getpid());
    path = std::filesystem::temp_directory_path() / oss.str();
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
    std::filesystem::create_directories(path, ec);
  }
  ~TempDir() {
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
  }
  TempDir(const TempDir&) = delete;
  TempDir& operator=(const TempDir&) = delete;
};

void write_text_file(const std::filesystem::path& p, const std::string& body) {
  std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
  ofs << body;
}

void create_sparse_file(const std::filesystem::path& p, uint64_t size_bytes) {
  {
    std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
  }
  std::filesystem::resize_file(p, size_bytes);
}

#define CHECK(cond)                                                                                \
  do {                                                                                             \
    if (!(cond)) {                                                                                 \
      std::cerr << "FAIL [" << __func__ << ":" << __LINE__ << "]: " #cond << "\n";                 \
      return false;                                                                                \
    }                                                                                              \
  } while (0)

#define CHECK_NEAR_U64(actual, expected, tol)                                                      \
  do {                                                                                             \
    const uint64_t _a = (actual);                                                                  \
    const uint64_t _e = (expected);                                                                \
    const uint64_t _d = (_a > _e) ? (_a - _e) : (_e - _a);                                         \
    if (_d > (tol)) {                                                                              \
      std::cerr << "FAIL [" << __func__ << ":" << __LINE__ << "]: " #actual "=" << _a              \
                << " expected=" << _e << " diff=" << _d << " > tol=" << (tol) << "\n";             \
      return false;                                                                                \
    }                                                                                              \
  } while (0)

bool test_host_query_and_parsers() {
  const uint64_t avail = bf::query_host_available_bytes();
  CHECK(avail > 256ULL * kMiB);

  bf::PlanArch arch = bf::PlanArch::Auto;
  CHECK(bf::parse_plan_arch("qwen4", arch) && arch == bf::PlanArch::Qwen4);
  CHECK(bf::parse_plan_arch("GLM5", arch) && arch == bf::PlanArch::Glm5);
  CHECK(bf::parse_plan_arch("dsv41", arch) && arch == bf::PlanArch::Dsv41);
  CHECK(bf::parse_plan_arch("inkling2", arch) && arch == bf::PlanArch::Inkling2);
  CHECK(!bf::parse_plan_arch("unknown_arch", arch));

  bf::PlanKvQuant kvq = bf::PlanKvQuant::Auto;
  CHECK(bf::parse_plan_kv_quant("bf16", kvq) && kvq == bf::PlanKvQuant::Bf16);
  CHECK(bf::parse_plan_kv_quant("fp8", kvq) && kvq == bf::PlanKvQuant::Fp8);
  CHECK(bf::parse_plan_kv_quant("q4", kvq) && kvq == bf::PlanKvQuant::Q4);
  CHECK(!bf::parse_plan_kv_quant("q3_invalid", kvq));

  std::cout << "[PASS] host_query_and_parsers (host_avail="
            << (static_cast<double>(avail) / static_cast<double>(kGiB)) << " GiB)\n";
  return true;
}

bool test_qwen4_multislot_bf16_vs_fp8_and_oom() {
  TempDir dir("qwen4");
  TempDir drafter("qwen4_drafter");

  write_text_file(dir.path / "config.json", R"({
    "model_type": "qwen4",
    "text_config": {
      "hidden_size": 2048,
      "vocab_size": 248320,
      "num_hidden_layers": 40,
      "num_key_value_heads": 2,
      "head_dim": 256,
      "indexer_kv_heads": 1,
      "indexer_head_dim": 128,
      "ple_layer_ids": [1]
    }
  })");
  // Realistic Qwen4-35B-A3B BF16 checkpoint (~70 GiB across 2 shards).
  create_sparse_file(dir.path / "model-00001-of-00002.safetensors", 35ULL * kGiB);
  create_sparse_file(dir.path / "model-00002-of-00002.safetensors", 35ULL * kGiB);
  create_sparse_file(drafter.path / "model.safetensors", 800ULL * kMiB);

  // 1. NVFP4 + ViT + DFlash2 + BF16 KV @ 131072 ctx x 4 slots on 36 GiB budget -> OOM!
  bf::MemoryPlanRequest req;
  req.arch = bf::PlanArch::Auto;  // auto-detect qwen4 from config.json
  req.model_dir = dir.path.string();
  req.nvfp4_dense = true;
  req.load_vision = true;
  req.load_drafter = true;
  req.max_ctx = 131072;
  req.max_slots = 4;
  req.kv_quant = bf::PlanKvQuant::Bf16;
  req.available_bytes_override = 36ULL * kGiB;

  const bf::MemoryPlanResult bf16_res = bf::plan_model_memory(req);
  CHECK(bf16_res.error.empty());
  CHECK(bf16_res.resolved_arch == bf::PlanArch::Qwen4);
  CHECK(bf16_res.resolved_kv_quant == bf::PlanKvQuant::Bf16);
  // Exact QSA BF16 KV: 10 * (2*2*256 + 1*128) * 2 = 23,040 B/tok (23.04 KB/tok)
  CHECK(bf16_res.kv_bytes_per_token == 23040ULL);
  // GDN recurrent state: 61.4 MB/slot
  CHECK_NEAR_U64(bf16_res.kv_fixed_bytes_per_slot, 61400000ULL, 1000ULL);
  // ViT ~0.83 GiB and DFlash2 ~0.75 GiB
  CHECK_NEAR_U64(bf16_res.vision_bytes, static_cast<uint64_t>(0.83 * static_cast<double>(kGiB)), kMiB);
  CHECK_NEAR_U64(bf16_res.drafter_bytes, static_cast<uint64_t>(0.75 * static_cast<double>(kGiB)), kMiB);
  // NVFP4 transforms 70 GiB BF16 -> ~22.3 GiB + 0.83 GiB ViT + 0.75 GiB DFlash2 (~23.9 GiB)
  CHECK(bf16_res.weight_bytes > 21ULL * kGiB && bf16_res.weight_bytes < 26ULL * kGiB);
  CHECK(bf16_res.reserve_bytes == 4ULL * kGiB);
  // 4 slots * 131072 * 23,040 B = ~11.25 GiB KV + ~0.23 GiB GDN -> total ~41.1 GiB > 36 GiB -> OOM!
  CHECK(!bf16_res.fits);
  CHECK(bf16_res.headroom_bytes < 0);
  CHECK(bf16_res.recommendation.find("--kv-quant fp8") != std::string::npos);
  CHECK(bf16_res.recommendation.find("--max-ctx") != std::string::npos);
  CHECK(bf16_res.recommendation.find("--max-slots") != std::string::npos);
  CHECK(bf16_res.recommended_kv_quant == bf::PlanKvQuant::Fp8);
  CHECK(bf16_res.recommended_max_slots >= 1 && bf16_res.recommended_max_slots < 4);

  const std::string report = bf16_res.format_human_report();
  CHECK(report.find("qwen4") != std::string::npos);
  CHECK(report.find("FAIL (OOM RISK)") != std::string::npos);
  CHECK(report.find("--kv-quant fp8") != std::string::npos);

  // 2. Switching to FP8 KV (11.52 KB/tok) on the exact same 36 GiB budget MUST FIT!
  req.kv_quant = bf::PlanKvQuant::Fp8;
  const bf::MemoryPlanResult fp8_res = bf::plan_model_memory(req);
  CHECK(fp8_res.kv_bytes_per_token == 11520ULL);
  CHECK(fp8_res.fits);
  CHECK(fp8_res.headroom_bytes > 0);
  CHECK(fp8_res.format_human_report().find("FIT") != std::string::npos);

  // 3. Explicit drafter_dir safetensors overrides the default 0.75 GiB estimate when load_drafter=true,
  //    and is ignored (0 bytes) when load_drafter=false.
  req.drafter_dir = drafter.path.string();
  const bf::MemoryPlanResult with_drafter_dir = bf::plan_model_memory(req);
  CHECK(with_drafter_dir.drafter_bytes == 800ULL * kMiB);

  req.load_drafter = false;
  const bf::MemoryPlanResult no_drafter = bf::plan_model_memory(req);
  CHECK(no_drafter.drafter_bytes == 0ULL);
  req.load_drafter = true;

  // 4. Unquantized BF16 weights vs NVFP4 weights must be significantly larger, and OOM recommendation
  //    must use valid CLI flags (--w4a16-dense, --tp-world) and never recommend unsupported --kv-quant q4.
  bf::MemoryPlanRequest req_bf16_w = req;
  req_bf16_w.nvfp4_dense = false;
  req_bf16_w.w4a16_dense = false;
  req_bf16_w.kv_quant = bf::PlanKvQuant::Fp8;
  const bf::MemoryPlanResult unquant = bf::plan_model_memory(req_bf16_w);
  CHECK(unquant.weight_bytes > bf16_res.weight_bytes + 40ULL * kGiB);
  CHECK(!unquant.fits);
  CHECK(unquant.recommendation.find("--w4a16-dense") != std::string::npos);
  CHECK(unquant.recommendation.find("--tp-world") != std::string::npos);
  CHECK(unquant.recommendation.find("--nvfp4-dense") == std::string::npos);
  CHECK(unquant.recommendation.find("--kv-quant q4") == std::string::npos);

  std::cout << "[PASS] qwen4_multislot_bf16_vs_fp8_and_oom\n";
  return true;
}

bool test_glm5_w8a16_dense_and_mla_kv() {
  TempDir dir("glm5");
  write_text_file(dir.path / "config.json", R"({
    "model_type": "glm5_next",
    "hidden_size": 4096,
    "num_hidden_layers": 45,
    "kv_lora_rank": 512,
    "qk_rope_head_dim": 64
  })");
  // 224 GiB checkpoint sharded TP=2 -> 112 GiB/rank.
  create_sparse_file(dir.path / "model-00001-of-00001.safetensors", 224ULL * kGiB);

  // DGX Spark GB10 121 GiB UMA.
  bf::MemoryPlanRequest req;
  req.arch = bf::PlanArch::Auto;
  req.model_dir = dir.path.string();
  req.tp_world = 2;
  req.tp_rank = 0;
  req.max_ctx = 131072;
  req.max_slots = 1;
  req.kv_quant = bf::PlanKvQuant::Auto;  // defaults to FP8 on GLM-5
  req.w8a16_dense = false;
  req.available_bytes_override = 118ULL * kGiB;

  const bf::MemoryPlanResult no_w8 = bf::plan_model_memory(req);
  CHECK(no_w8.resolved_arch == bf::PlanArch::Glm5);
  CHECK(no_w8.resolved_kv_quant == bf::PlanKvQuant::Fp8);
  CHECK(no_w8.weight_bytes == 112ULL * kGiB);
  CHECK_NEAR_U64(no_w8.kv_bytes_per_token, static_cast<uint64_t>(std::llround(6.23 * static_cast<double>(kKiB))), 2ULL);
  // GLM-5 KDA recurrent state: 34 KDA layers * 64 heads * 128 * 128 * 8 bytes (st_rec[0]+st_rec[1]) / tp_world(2).
  CHECK(no_w8.kv_fixed_bytes_per_slot == 34ULL * 64ULL * 128ULL * 128ULL * 8ULL / 2ULL);
  CHECK_NEAR_U64(no_w8.scratch_bytes, static_cast<uint64_t>(std::llround(1.8 * static_cast<double>(kGiB))), kMiB);
  CHECK(no_w8.reserve_bytes == 4ULL * kGiB);
  // 112 + ~0.95 + 1.8 + 4.0 = ~118.75 GiB > 118 GiB -> OOM, recommends --w8a16-dense (and never --kv-quant q4)!
  CHECK(!no_w8.fits);
  CHECK(no_w8.recommendation.find("--w8a16-dense") != std::string::npos);
  CHECK(no_w8.recommendation.find("--kv-quant q4") == std::string::npos);

  // Enabling w8a16_dense saves exact 3.75 GiB/rank -> fits cleanly!
  req.w8a16_dense = true;
  const bf::MemoryPlanResult with_w8 = bf::plan_model_memory(req);
  const uint64_t expected_savings = static_cast<uint64_t>(std::llround(3.75 * static_cast<double>(kGiB)));
  CHECK_NEAR_U64(no_w8.weight_bytes - with_w8.weight_bytes, expected_savings, 16ULL);
  CHECK(with_w8.fits);
  CHECK(with_w8.headroom_bytes > 2LL * static_cast<int64_t>(kGiB));

  // Verify BF16 MLA KV is exactly 2x FP8 (~12.46 KiB/tok).
  req.kv_quant = bf::PlanKvQuant::Bf16;
  const bf::MemoryPlanResult bf16_kv = bf::plan_model_memory(req);
  CHECK_NEAR_U64(bf16_kv.kv_bytes_per_token, static_cast<uint64_t>(std::llround(12.46 * static_cast<double>(kKiB))),
                 2ULL);
  CHECK(bf16_kv.kv_bytes > with_w8.kv_bytes);

  std::cout << "[PASS] glm5_w8a16_dense_and_mla_kv\n";
  return true;
}

bool test_dsv41_rank_cache_and_fallback() {
  TempDir model_dir("dsv41_model");
  TempDir cache_dir("dsv41_cache");

  write_text_file(model_dir.path / "config.json", R"({
    "model_type": "deepseek_v41",
    "text_config": {
      "num_hidden_layers": 40,
      "hidden_size": 5120,
      "head_dim": 512,
      "qk_rope_head_dim": 64,
      "kv_source_layer_ids": [0, 4, 8, 12, 16, 20, 24, 28, 32, 36]
    }
  })");
  // Fallback raw safetensors: 210 GiB total (105 GiB/rank at TP=2)
  create_sparse_file(model_dir.path / "model.safetensors", 210ULL * kGiB);

  // Per-rank AOT cache files: rank 0 = 55 + 40 = 95 GiB, rank 1 = 92 GiB.
  create_sparse_file(cache_dir.path / "rank0of2-000.bin", 55ULL * kGiB);
  create_sparse_file(cache_dir.path / "rank0of2-001.bin", 40ULL * kGiB);
  create_sparse_file(cache_dir.path / "rank1of2-000.bin", 92ULL * kGiB);

  bf::MemoryPlanRequest req;
  req.arch = bf::PlanArch::Auto;
  req.model_dir = model_dir.path.string();
  req.cache_dir = cache_dir.path.string();
  req.tp_world = 2;
  req.tp_rank = 0;
  req.max_ctx = 65536;
  req.max_slots = 1;
  req.available_bytes_override = 121ULL * kGiB;

  const bf::MemoryPlanResult r0 = bf::plan_model_memory(req);
  CHECK(r0.resolved_arch == bf::PlanArch::Dsv41);
  CHECK(r0.weight_bytes == 95ULL * kGiB);
  CHECK_NEAR_U64(r0.scratch_bytes, static_cast<uint64_t>(std::llround(3.5 * static_cast<double>(kGiB))), kMiB);
  CHECK(r0.reserve_bytes == 4ULL * kGiB);
  CHECK(r0.fits);

  // Rank 1 uses its own exact 92 GiB cache file.
  req.tp_rank = 1;
  const bf::MemoryPlanResult r1 = bf::plan_model_memory(req);
  CHECK(r1.weight_bytes == 92ULL * kGiB);
  CHECK(r1.fits);

  // Without cache_dir, falls back to total_safetensors / tp_world = 105 GiB.
  req.cache_dir.clear();
  const bf::MemoryPlanResult fb = bf::plan_model_memory(req);
  CHECK(fb.weight_bytes == 105ULL * kGiB);
  CHECK(fb.fits);

  // Explicit nonexistent cache_dir MUST fail with an error even when model_dir is valid!
  req.cache_dir = "/tmp/bf_nonexistent_cache_dir_999999";
  const bf::MemoryPlanResult bad_cache = bf::plan_model_memory(req);
  CHECK(!bad_cache.fits);
  CHECK(!bad_cache.error.empty());
  CHECK(bad_cache.error.find("cache_dir") != std::string::npos);

  std::cout << "[PASS] dsv41_rank_cache_and_fallback\n";
  return true;
}

bool test_inkling2_q4_vs_bf16_q8_attn_and_dspark() {
  TempDir dir("inkling2");
  // Inkling-2 Mini looped geometry: 30 layers, core [0..30) x 3 passes -> 15 global visits, 75 local visits.
  // 8 KV heads, head_dim 128 -> BF16 global KV = 15 * 2 * 8 * 128 * 2 = 61,440 B/tok (~60 KiB/tok).
  // Q4 Hadamard (9/32 of BF16) -> 17,280 B/tok (~17 KB/tok).
  write_text_file(dir.path / "config.json", R"({
    "model_type": "inkling2_loop",
    "text_config": {
      "hidden_size": 2880,
      "num_hidden_layers": 30,
      "num_key_value_heads": 8,
      "head_dim": 128,
      "sliding_window": 1024,
      "loop_config": {
        "core_start": 0,
        "core_end": 30,
        "num_passes": 3
      }
    }
  })");
  create_sparse_file(dir.path / "model-00001-of-00001.safetensors", 104ULL * kGiB);
  // Touch mtp.safetensors to signal DSpark presence (~0.9 GiB).
  create_sparse_file(dir.path / "mtp.safetensors", 1024ULL);

  // 1. BF16 KV @ 131072 ctx with load_drafter=true on 116 GiB budget -> OOM!
  bf::MemoryPlanRequest req;
  req.arch = bf::PlanArch::Auto;
  req.model_dir = dir.path.string();
  req.tp_world = 1;
  req.max_ctx = 131072;
  req.max_slots = 1;
  req.kv_quant = bf::PlanKvQuant::Bf16;
  req.q8_attn = false;
  req.load_drafter = true;
  req.available_bytes_override = 116ULL * kGiB;

  const bf::MemoryPlanResult bf16 = bf::plan_model_memory(req);
  CHECK(bf16.resolved_arch == bf::PlanArch::Inkling2);
  CHECK(bf16.kv_bytes_per_token == 61440ULL);  // 60.0 KiB/tok (~61.4 KB/tok)
  CHECK_NEAR_U64(bf16.drafter_bytes, static_cast<uint64_t>(std::llround(0.9 * static_cast<double>(kGiB))), kMiB);
  CHECK_NEAR_U64(bf16.weight_bytes, 104ULL * kGiB + bf16.drafter_bytes, 16ULL);
  CHECK(bf16.reserve_bytes == 3ULL * kGiB);
  // 104.9 weights + ~8.4 KV + 1.5 scratch + 3.0 reserve = ~117.8 GiB > 116 GiB -> OOM!
  CHECK(!bf16.fits);
  CHECK(bf16.headroom_bytes < 0);
  CHECK(bf16.recommendation.find("--kv-quant q4") != std::string::npos);
  CHECK(bf16.recommendation.find("--kv-quant fp8") == std::string::npos);
  CHECK(bf16.recommendation.find("--max-ctx") != std::string::npos);
  CHECK(bf16.recommendation.find("--q8-attn") != std::string::npos);
  CHECK(bf16.recommended_kv_quant == bf::PlanKvQuant::Q4);
  CHECK(bf16.recommended_max_ctx > 0 && bf16.recommended_max_ctx < 131072);

  // 1b. With load_drafter=false, mtp.safetensors MUST NOT be counted in drafter_bytes!
  bf::MemoryPlanRequest req_no_draft = req;
  req_no_draft.load_drafter = false;
  const bf::MemoryPlanResult no_draft = bf::plan_model_memory(req_no_draft);
  CHECK(no_draft.drafter_bytes == 0ULL);
  CHECK(no_draft.weight_bytes == 104ULL * kGiB);

  // 2. Switching to Q4 Hadamard KV drops global KV from 61,440 B/tok -> 17,280 B/tok (3.556x!) and FITS!
  req.kv_quant = bf::PlanKvQuant::Q4;
  const bf::MemoryPlanResult q4 = bf::plan_model_memory(req);
  CHECK(q4.kv_bytes_per_token == 17280ULL);  // 16.875 KiB/tok (~17.3 KB/tok)
  CHECK(q4.fits);
  CHECK(q4.headroom_bytes > 3LL * static_cast<int64_t>(kGiB));
  const double kv_ratio = static_cast<double>(bf16.kv_bytes_per_token) / static_cast<double>(q4.kv_bytes_per_token);
  CHECK(std::fabs(kv_ratio - (32.0 / 9.0)) < 0.01);

  // 3. Enabling q8_attn subtracts ~3.8 GiB/rank.
  req.q8_attn = true;
  const bf::MemoryPlanResult q4_q8 = bf::plan_model_memory(req);
  const uint64_t q8_savings = static_cast<uint64_t>(std::llround(3.8 * static_cast<double>(kGiB)));
  CHECK_NEAR_U64(q4.weight_bytes - q4_q8.weight_bytes, q8_savings, 16ULL);

  // 4. Config scaling check: doubling num_key_value_heads doubles kv_bytes_per_token!
  TempDir dir_wide("inkling2_wide");
  write_text_file(dir_wide.path / "config.json", R"({
    "model_type": "inkling2_loop",
    "text_config": {
      "hidden_size": 2880,
      "num_hidden_layers": 30,
      "num_key_value_heads": 16,
      "head_dim": 128,
      "sliding_window": 2048,
      "loop_config": {
        "core_start": 0,
        "core_end": 30,
        "num_passes": 3
      }
    }
  })");
  create_sparse_file(dir_wide.path / "model.safetensors", 104ULL * kGiB);
  bf::MemoryPlanRequest req_wide = req;
  req_wide.model_dir = dir_wide.path.string();
  req_wide.kv_quant = bf::PlanKvQuant::Bf16;
  const bf::MemoryPlanResult wide_res = bf::plan_model_memory(req_wide);
  CHECK(wide_res.kv_bytes_per_token == bf16.kv_bytes_per_token * 2ULL);
  CHECK(wide_res.kv_fixed_bytes_per_slot > bf16.kv_fixed_bytes_per_slot * 2ULL);

  // 5. Missing directory yields clean error and fits=false.
  bf::MemoryPlanRequest bad_req;
  bad_req.model_dir = "/tmp/bf_nonexistent_model_dir_999999";
  bad_req.available_bytes_override = 128ULL * kGiB;
  const bf::MemoryPlanResult bad_res = bf::plan_model_memory(bad_req);
  CHECK(!bad_res.fits);
  CHECK(!bad_res.error.empty());

  // 6. Existing model_dir with 0 weight files MUST fail (never false FIT!).
  TempDir empty_dir("empty_model");
  write_text_file(empty_dir.path / "config.json", R"({"model_type": "qwen4"})");
  bf::MemoryPlanRequest empty_req;
  empty_req.model_dir = empty_dir.path.string();
  empty_req.available_bytes_override = 128ULL * kGiB;
  const bf::MemoryPlanResult empty_res = bf::plan_model_memory(empty_req);
  CHECK(!empty_res.fits);
  CHECK(!empty_res.error.empty());
  CHECK(empty_res.error.find("no model weights") != std::string::npos);

  std::cout << "[PASS] inkling2_q4_vs_bf16_q8_attn_and_dspark\n";
  return true;
}

}  // namespace

int main() {
  bool ok = true;
  ok &= test_host_query_and_parsers();
  ok &= test_qwen4_multislot_bf16_vs_fp8_and_oom();
  ok &= test_glm5_w8a16_dense_and_mla_kv();
  ok &= test_dsv41_rank_cache_and_fallback();
  ok &= test_inkling2_q4_vs_bf16_q8_attn_and_dspark();
  if (!ok) {
    std::cerr << "FAILED: mem_planner_test\n";
    return 1;
  }
  std::cout << "ALL PASS: mem_planner_test\n";
  return 0;
}
