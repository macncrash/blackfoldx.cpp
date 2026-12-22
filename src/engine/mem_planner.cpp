#include "blackfold/mem_planner.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <string_view>
#include <vector>

#if defined(__linux__)
#include <unistd.h>
#elif defined(__APPLE__)
#include <mach/mach.h>
#include <mach/vm_statistics.h>
#include <sys/sysctl.h>
#endif

namespace bf {
namespace {

constexpr uint64_t kKiB = 1024ULL;
constexpr uint64_t kMiB = 1024ULL * 1024ULL;
constexpr uint64_t kGiB = 1024ULL * 1024ULL * 1024ULL;

uint64_t gib_bytes(double gib) noexcept {
  return static_cast<uint64_t>(std::llround(gib * static_cast<double>(kGiB)));
}

uint64_t align_up_u64(uint64_t v, uint64_t a) noexcept {
  if (a == 0) return v;
  return ((v + a - 1ULL) / a) * a;
}

std::string to_lower_ascii(std::string s) {
  for (char& c : s) {
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  }
  return s;
}

std::string format_gib(uint64_t bytes) {
  std::ostringstream oss;
  oss << std::fixed << std::setprecision(2) << (static_cast<double>(bytes) / static_cast<double>(kGiB)) << " GiB";
  return oss.str();
}

std::string format_signed_gib(int64_t bytes) {
  std::ostringstream oss;
  const char* sign = (bytes >= 0) ? "+" : "-";
  const double mag = std::fabs(static_cast<double>(bytes)) / static_cast<double>(kGiB);
  oss << sign << std::fixed << std::setprecision(2) << mag << " GiB";
  return oss.str();
}

// -----------------------------------------------------------------------------
// Minimal zero-dependency JSON reader for inspecting model_dir/config.json.
// -----------------------------------------------------------------------------

struct JsonCursor {
  std::string_view s;
  size_t i = 0;

  void skip_ws() {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\n' || s[i] == '\r' || s[i] == '\t')) ++i;
  }
  char peek() {
    skip_ws();
    return i < s.size() ? s[i] : '\0';
  }
  bool consume(char c) {
    skip_ws();
    if (i < s.size() && s[i] == c) {
      ++i;
      return true;
    }
    return false;
  }
  bool parse_string(std::string& out) {
    skip_ws();
    if (i >= s.size() || s[i] != '"') return false;
    ++i;
    out.clear();
    while (i < s.size()) {
      char c = s[i++];
      if (c == '"') return true;
      if (c == '\\' && i < s.size()) {
        char e = s[i++];
        switch (e) {
          case 'n': out.push_back('\n'); break;
          case 'r': out.push_back('\r'); break;
          case 't': out.push_back('\t'); break;
          default: out.push_back(e); break;
        }
      } else {
        out.push_back(c);
      }
    }
    return false;
  }
  bool parse_number(double& out) {
    skip_ws();
    size_t start = i;
    if (i < s.size() && (s[i] == '-' || s[i] == '+')) ++i;
    while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) ++i;
    if (i < s.size() && s[i] == '.') {
      ++i;
      while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) ++i;
    }
    if (i < s.size() && (s[i] == 'e' || s[i] == 'E')) {
      ++i;
      if (i < s.size() && (s[i] == '+' || s[i] == '-')) ++i;
      while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) ++i;
    }
    if (i == start) return false;
    std::string tmp(s.substr(start, i - start));
    char* end = nullptr;
    out = std::strtod(tmp.c_str(), &end);
    return end == tmp.c_str() + tmp.size();
  }
  bool parse_i64(int64_t& out) {
    double d = 0.0;
    if (!parse_number(d)) return false;
    out = static_cast<int64_t>(std::llround(d));
    return true;
  }
  bool parse_int_array(std::vector<int64_t>& out) {
    out.clear();
    if (!consume('[')) return false;
    if (peek() == ']') {
      consume(']');
      return true;
    }
    while (true) {
      int64_t v = 0;
      if (!parse_i64(v)) return false;
      out.push_back(v);
      if (consume(',')) continue;
      return consume(']');
    }
  }
  bool parse_string_array(std::vector<std::string>& out) {
    out.clear();
    if (!consume('[')) return false;
    if (peek() == ']') {
      consume(']');
      return true;
    }
    while (true) {
      std::string v;
      if (!parse_string(v)) return false;
      out.push_back(std::move(v));
      if (consume(',')) continue;
      return consume(']');
    }
  }
  bool skip_value() {
    char c = peek();
    if (c == '"') {
      std::string dummy;
      return parse_string(dummy);
    }
    if (c == '{') {
      consume('{');
      if (peek() == '}') return consume('}');
      while (true) {
        std::string k;
        if (!parse_string(k) || !consume(':') || !skip_value()) return false;
        if (consume(',')) continue;
        return consume('}');
      }
    }
    if (c == '[') {
      consume('[');
      if (peek() == ']') return consume(']');
      while (true) {
        if (!skip_value()) return false;
        if (consume(',')) continue;
        return consume(']');
      }
    }
    if (s.compare(i, 4, "true") == 0) { i += 4; return true; }
    if (s.compare(i, 5, "false") == 0) { i += 5; return true; }
    if (s.compare(i, 4, "null") == 0) { i += 4; return true; }
    double d = 0.0;
    return parse_number(d);
  }
};

struct ParsedModelMeta {
  bool loaded = false;
  std::string model_type;
  bool has_quant_config = false;
  bool has_vision_config = false;
  bool has_mtp_config = false;

  int64_t hidden_size = 0;
  int64_t vocab_size = 0;
  int64_t num_hidden_layers = 0;
  int64_t num_attention_heads = 0;
  int64_t num_key_value_heads = 0;
  int64_t swa_num_key_value_heads = 0;
  int64_t head_dim = 0;
  int64_t swa_head_dim = 0;
  int64_t qk_rope_head_dim = 0;
  int64_t kv_lora_rank = 0;
  int64_t sliding_window = 0;

  // Qwen4 / linear-attention & indexer fields
  int64_t linear_num_value_heads = 0;
  int64_t linear_key_head_dim = 0;
  int64_t linear_value_head_dim = 0;
  int64_t indexer_kv_heads = 0;
  int64_t indexer_head_dim = 0;

  // Inkling-2 loop_config
  bool loop_enabled = false;
  int64_t loop_core_start = 0;
  int64_t loop_core_end = 0;
  int64_t loop_passes = 1;

  std::vector<std::string> layer_types;
  std::vector<int64_t> kv_source_layer_ids;
  std::vector<int64_t> ple_layer_ids;
};

bool parse_loop_config(JsonCursor& c, ParsedModelMeta& out) {
  if (c.peek() == 'n') return c.skip_value();
  if (!c.consume('{')) return false;
  out.loop_enabled = true;
  if (c.peek() == '}') return c.consume('}');
  while (true) {
    std::string k;
    if (!c.parse_string(k) || !c.consume(':')) return false;
    int64_t iv = 0;
    if (k == "core_start" && c.parse_i64(iv)) out.loop_core_start = iv;
    else if (k == "core_end" && c.parse_i64(iv)) out.loop_core_end = iv;
    else if (k == "num_passes" && c.parse_i64(iv)) out.loop_passes = iv;
    else if (!c.skip_value()) return false;
    if (c.consume(',')) continue;
    return c.consume('}');
  }
}

bool parse_config_object(JsonCursor& c, ParsedModelMeta& out, bool is_root) {
  if (!c.consume('{')) return false;
  if (c.peek() == '}') return c.consume('}');
  while (true) {
    std::string k;
    if (!c.parse_string(k) || !c.consume(':')) return false;
    int64_t iv = 0;
    std::string sv;
    std::vector<int64_t> iarr;
    std::vector<std::string> sarr;
    if (k == "model_type" && c.peek() == '"' && c.parse_string(sv)) {
      if (out.model_type.empty() || is_root) out.model_type = sv;
    } else if (k == "text_config" && c.peek() == '{') {
      if (!parse_config_object(c, out, false)) return false;
    } else if (k == "loop_config") {
      if (!parse_loop_config(c, out)) return false;
    } else if (k == "quantization_config" || k == "quant_method") {
      if (c.peek() != 'n') out.has_quant_config = true;
      if (!c.skip_value()) return false;
    } else if (k == "vision_config") {
      if (c.peek() == '{') out.has_vision_config = true;
      if (!c.skip_value()) return false;
    } else if (k == "mtp_config") {
      if (c.peek() == '{') out.has_mtp_config = true;
      if (!c.skip_value()) return false;
    } else if (k == "hidden_size" && c.parse_i64(iv)) {
      out.hidden_size = iv;
    } else if (k == "vocab_size" && c.parse_i64(iv)) {
      out.vocab_size = iv;
    } else if (k == "num_hidden_layers" && c.parse_i64(iv)) {
      out.num_hidden_layers = iv;
    } else if (k == "num_attention_heads" && c.parse_i64(iv)) {
      out.num_attention_heads = iv;
    } else if (k == "num_key_value_heads" && c.parse_i64(iv)) {
      out.num_key_value_heads = iv;
    } else if (k == "swa_num_key_value_heads" && c.parse_i64(iv)) {
      out.swa_num_key_value_heads = iv;
    } else if (k == "head_dim" && c.parse_i64(iv)) {
      out.head_dim = iv;
    } else if (k == "swa_head_dim" && c.parse_i64(iv)) {
      out.swa_head_dim = iv;
    } else if (k == "qk_rope_head_dim" && c.parse_i64(iv)) {
      out.qk_rope_head_dim = iv;
    } else if (k == "kv_lora_rank" && c.parse_i64(iv)) {
      out.kv_lora_rank = iv;
    } else if ((k == "sliding_window" || k == "sliding_window_size") && c.parse_i64(iv)) {
      out.sliding_window = iv;
    } else if (k == "linear_num_value_heads" && c.parse_i64(iv)) {
      out.linear_num_value_heads = iv;
    } else if (k == "linear_key_head_dim" && c.parse_i64(iv)) {
      out.linear_key_head_dim = iv;
    } else if (k == "linear_value_head_dim" && c.parse_i64(iv)) {
      out.linear_value_head_dim = iv;
    } else if (k == "indexer_kv_heads" && c.parse_i64(iv)) {
      out.indexer_kv_heads = iv;
    } else if (k == "indexer_head_dim" && c.parse_i64(iv)) {
      out.indexer_head_dim = iv;
    } else if (k == "layer_types" && c.peek() == '[' && c.parse_string_array(sarr)) {
      out.layer_types = std::move(sarr);
    } else if (k == "kv_source_layer_ids" && c.peek() == '[' && c.parse_int_array(iarr)) {
      out.kv_source_layer_ids = std::move(iarr);
    } else if (k == "ple_layer_ids" && c.peek() == '[' && c.parse_int_array(iarr)) {
      out.ple_layer_ids = std::move(iarr);
    } else if (!c.skip_value()) {
      return false;
    }
    if (c.consume(',')) continue;
    return c.consume('}');
  }
}

ParsedModelMeta load_model_meta(const std::string& model_dir) {
  ParsedModelMeta meta;
  if (model_dir.empty()) return meta;
  std::error_code ec;
  std::filesystem::path p(model_dir);
  if (std::filesystem::is_regular_file(p, ec)) {
    p = p.parent_path();
  }
  const std::filesystem::path cfg_path = p / "config.json";
  std::ifstream ifs(cfg_path);
  if (!ifs) return meta;
  std::ostringstream oss;
  oss << ifs.rdbuf();
  const std::string raw = oss.str();

  JsonCursor cur{raw, 0};
  if (parse_config_object(cur, meta, true)) {
    meta.loaded = true;
  }
  // Secondary scan for EXL3 / NVFP4 markers that may appear in nested quantization blocks.
  if (raw.find("\"exl3\"") != std::string::npos || raw.find("\"nvfp4\"") != std::string::npos ||
      raw.find("\"mxfp4\"") != std::string::npos) {
    meta.has_quant_config = true;
  }
  return meta;
}

// -----------------------------------------------------------------------------
// Disk footprint scanners (stat-only, zero file opens / zero allocations).
// -----------------------------------------------------------------------------

struct DiskScan {
  uint64_t base_safetensors_bytes = 0;
  uint64_t mtp_safetensors_bytes = 0;
  bool has_mtp_safetensors = false;
  size_t safetensors_files = 0;
  bool dir_exists = false;
};

bool ends_with(std::string_view s, std::string_view suffix) noexcept {
  return s.size() >= suffix.size() && s.substr(s.size() - suffix.size()) == suffix;
}

bool starts_with(std::string_view s, std::string_view prefix) noexcept {
  return s.size() >= prefix.size() && s.substr(0, prefix.size()) == prefix;
}

DiskScan scan_safetensors_dir(const std::string& dir_or_file, bool separate_mtp) {
  DiskScan out;
  if (dir_or_file.empty()) return out;
  std::error_code ec;
  const std::filesystem::path p(dir_or_file);
  if (!std::filesystem::exists(p, ec)) return out;
  out.dir_exists = true;

  if (std::filesystem::is_regular_file(p, ec)) {
    const std::string fname = p.filename().string();
    if (ends_with(fname, ".safetensors")) {
      const uint64_t sz = std::filesystem::file_size(p, ec);
      if (!ec) {
        if (separate_mtp && fname == "mtp.safetensors") {
          out.has_mtp_safetensors = true;
          out.mtp_safetensors_bytes = sz;
        } else {
          out.base_safetensors_bytes += sz;
        }
        ++out.safetensors_files;
      }
    }
    return out;
  }

  for (const auto& entry : std::filesystem::directory_iterator(p, ec)) {
    if (ec) break;
    std::error_code fec;
    if (!entry.is_regular_file(fec) || fec) continue;
    const std::string fname = entry.path().filename().string();
    if (!ends_with(fname, ".safetensors")) continue;
    const uint64_t sz = entry.file_size(fec);
    if (fec) continue;
    if (separate_mtp && fname == "mtp.safetensors") {
      out.has_mtp_safetensors = true;
      out.mtp_safetensors_bytes += sz;
    } else {
      out.base_safetensors_bytes += sz;
    }
    ++out.safetensors_files;
  }
  return out;
}

struct RankCacheScan {
  uint64_t bytes = 0;
  size_t files = 0;
  bool dir_exists = false;
};

RankCacheScan scan_dsv41_rank_cache(const std::string& cache_dir, int tp_rank, int tp_world) {
  RankCacheScan out;
  if (cache_dir.empty()) return out;
  std::error_code ec;
  const std::filesystem::path p(cache_dir);
  if (!std::filesystem::exists(p, ec) || !std::filesystem::is_directory(p, ec)) return out;
  out.dir_exists = true;

  const std::string prefix_dash = "rank" + std::to_string(tp_rank) + "of" + std::to_string(tp_world) + "-";
  const std::string exact_name = "rank" + std::to_string(tp_rank) + "of" + std::to_string(tp_world) + ".bin";

  for (const auto& entry : std::filesystem::directory_iterator(p, ec)) {
    if (ec) break;
    std::error_code fec;
    if (!entry.is_regular_file(fec) || fec) continue;
    const std::string fname = entry.path().filename().string();
    const bool matches =
        (fname == exact_name) || (starts_with(fname, prefix_dash) && ends_with(fname, ".bin"));
    if (!matches) continue;
    const uint64_t sz = entry.file_size(fec);
    if (!fec) {
      out.bytes += sz;
      ++out.files;
    }
  }
  return out;
}

PlanArch detect_arch(const MemoryPlanRequest& req, const ParsedModelMeta& meta, bool has_rank_cache) {
  if (req.arch != PlanArch::Auto) return req.arch;
  const std::string mt = to_lower_ascii(meta.model_type);
  if (mt.find("deepseek_v41") != std::string::npos || mt.find("dsv41") != std::string::npos) {
    return PlanArch::Dsv41;
  }
  if (mt.find("glm5") != std::string::npos || mt.find("glm_5") != std::string::npos) {
    return PlanArch::Glm5;
  }
  if (mt.find("inkling2") != std::string::npos || mt.find("inkling_2") != std::string::npos) {
    return PlanArch::Inkling2;
  }
  if (mt.find("qwen4") != std::string::npos || mt.find("qwen3_5") != std::string::npos ||
      mt.find("qwen") != std::string::npos) {
    return PlanArch::Qwen4;
  }
  if (has_rank_cache) return PlanArch::Dsv41;
  return PlanArch::Qwen4;
}

PlanKvQuant default_kv_quant_for(PlanArch arch) noexcept {
  switch (arch) {
    case PlanArch::Glm5:
    case PlanArch::Dsv41:
      return PlanKvQuant::Fp8;
    case PlanArch::Qwen4:
    case PlanArch::Inkling2:
    case PlanArch::Auto:
      return PlanKvQuant::Bf16;
  }
  return PlanKvQuant::Bf16;
}

struct KvCalc {
  uint64_t bytes_per_token = 0;
  uint64_t fixed_bytes_per_slot = 0;
  uint64_t total_kv_bytes = 0;
};

KvCalc compute_kv_for_arch(PlanArch arch, const ParsedModelMeta& meta, PlanKvQuant kvq,
                           int tp_world, int max_ctx, int max_slots) {
  KvCalc out;
  const uint64_t ctx = static_cast<uint64_t>(std::max(1, max_ctx));
  const uint64_t slots = static_cast<uint64_t>(std::max(1, max_slots));
  const uint64_t tp = static_cast<uint64_t>(std::max(1, tp_world));

  auto quant_scale = [](PlanKvQuant q) -> double {
    switch (q) {
      case PlanKvQuant::Bf16:
      case PlanKvQuant::Auto:
        return 1.0;
      case PlanKvQuant::Fp8:
        return 0.5;
      case PlanKvQuant::Q4:
        // Q4 Hadamard: 16B packed nibbles + 2B FP16 scale per 32 elements = 18/64 = 9/32 of BF16.
        return 9.0 / 32.0;
    }
    return 1.0;
  };

  switch (arch) {
    case PlanArch::Qwen4: {
      // Qwen4-35B-A3B defaults:
      //   GDN state: 61.4 MB/slot (30 linear_attn layers)
      //   QSA KV:    23.04 KB/tok BF16 (10 QSA layers * (2*2*256 + 1*128) * 2B = 23,040 B/tok)
      //              11.52 KB/tok FP8  (11,520 B/tok)
      uint64_t gdn_layers = 30;
      uint64_t qsa_layers = 10;
      if (!meta.layer_types.empty()) {
        gdn_layers = 0;
        qsa_layers = 0;
        for (const auto& lt : meta.layer_types) {
          if (lt == "linear_attention" || lt == "gated_deltanet") ++gdn_layers;
          else ++qsa_layers;
        }
      } else if (meta.num_hidden_layers > 0) {
        qsa_layers = static_cast<uint64_t>(meta.num_hidden_layers / 4);
        gdn_layers = static_cast<uint64_t>(meta.num_hidden_layers) - qsa_layers;
      }

      if (meta.linear_num_value_heads > 0 && meta.linear_key_head_dim > 0 && meta.linear_value_head_dim > 0) {
        out.fixed_bytes_per_slot = gdn_layers * static_cast<uint64_t>(meta.linear_num_value_heads) *
                                   static_cast<uint64_t>(meta.linear_key_head_dim) *
                                   static_cast<uint64_t>(meta.linear_value_head_dim) * 4ULL;
      } else {
        // 61.4 MB/slot scaled proportionally if layer count differs from 30 GDN layers.
        out.fixed_bytes_per_slot = static_cast<uint64_t>(
            std::llround(61.4 * 1000.0 * 1000.0 * (static_cast<double>(gdn_layers) / 30.0)));
      }

      const uint64_t kv_heads = meta.num_key_value_heads > 0 ? static_cast<uint64_t>(meta.num_key_value_heads) : 2ULL;
      const uint64_t hdim = meta.head_dim > 0 ? static_cast<uint64_t>(meta.head_dim) : 256ULL;
      const uint64_t idx_kv = meta.indexer_kv_heads > 0 ? static_cast<uint64_t>(meta.indexer_kv_heads) : 1ULL;
      const uint64_t idx_dim = meta.indexer_head_dim > 0 ? static_cast<uint64_t>(meta.indexer_head_dim) : 128ULL;
      const uint64_t bf16_bpt = qsa_layers * (2ULL * kv_heads * hdim + idx_kv * idx_dim) * 2ULL;
      out.bytes_per_token = static_cast<uint64_t>(std::llround(static_cast<double>(bf16_bpt) * quant_scale(kvq)));
      out.total_kv_bytes = slots * (out.fixed_bytes_per_slot + out.bytes_per_token * ctx);
      break;
    }

    case PlanArch::Glm5: {
      // GLM-5 MLA KV: 6.23 KiB/tok FP8 or 12.46 KiB/tok BF16 (default 11 MLA layers out of 45).
      uint64_t mla_layers = 11;
      uint64_t kda_layers = 34;
      if (!meta.layer_types.empty()) {
        mla_layers = 0;
        kda_layers = 0;
        for (const auto& lt : meta.layer_types) {
          if (lt == "linear_attention") ++kda_layers;
          else ++mla_layers;
        }
      } else if (meta.num_hidden_layers > 0) {
        mla_layers = static_cast<uint64_t>((meta.num_hidden_layers + 0) / 4);
        if (mla_layers == 0) mla_layers = 1;
        kda_layers = static_cast<uint64_t>(meta.num_hidden_layers) - mla_layers;
      }

      const double layer_ratio = static_cast<double>(mla_layers) / 11.0;
      const double bf16_bpt = 12.46 * static_cast<double>(kKiB) * layer_ratio;
      out.bytes_per_token = static_cast<uint64_t>(std::llround(bf16_bpt * quant_scale(kvq)));
      // KDA linear-attention recurrent state: 2 * sizeof(float) = 8 bytes/elem (st_rec[0] + st_rec[1]).
      out.fixed_bytes_per_slot = static_cast<uint64_t>(kda_layers) * 64ULL * 128ULL * 128ULL * 8ULL / tp;
      out.total_kv_bytes = slots * (out.fixed_bytes_per_slot + out.bytes_per_token * ctx);
      break;
    }

    case PlanArch::Dsv41: {
      // DeepSeek-V4.1 compressed KV sharing across kv_source_layer_ids.
      const uint64_t kv_sources = !meta.kv_source_layer_ids.empty()
                                      ? static_cast<uint64_t>(meta.kv_source_layer_ids.size())
                                      : 10ULL;
      const uint64_t hdim = meta.head_dim > 0 ? static_cast<uint64_t>(meta.head_dim) : 512ULL;
      const uint64_t rope_dim = meta.qk_rope_head_dim > 0 ? static_cast<uint64_t>(meta.qk_rope_head_dim) : 64ULL;
      const uint64_t bf16_bpt = kv_sources * (hdim + rope_dim) * 2ULL;
      out.bytes_per_token = static_cast<uint64_t>(std::llround(static_cast<double>(bf16_bpt) * quant_scale(kvq)));
      out.fixed_bytes_per_slot = 0;
      out.total_kv_bytes = slots * (out.bytes_per_token * ctx);
      break;
    }

    case PlanArch::Inkling2:
    case PlanArch::Auto: {
      // Inkling-2 global + sliding-window KV arena:
      //   Global layers: ((layer + 1) % 6) == 0, expanded across loop_config visits.
      //   Inkling-2 Mini defaults (15 global visits, 75 sliding visits, 8 KV heads, head_dim 128):
      //     BF16: 15 * 2 * 8 * 128 * 2 = 61,440 B/tok (~60 KiB/tok)
      //     Q4 Hadamard (9/32):        = 17,280 B/tok (~17 KB/tok)
      uint64_t global_visits = 0;
      uint64_t local_visits = 0;

      if (meta.num_hidden_layers > 0) {
        const int64_t nlayers = meta.num_hidden_layers;
        auto count_layer = [&](int64_t layer) {
          if (((layer + 1) % 6) == 0) ++global_visits;
          else ++local_visits;
        };
        if (meta.loop_enabled && meta.loop_passes > 1 && meta.loop_core_end > meta.loop_core_start &&
            meta.loop_core_end <= nlayers) {
          for (int64_t l = 0; l < meta.loop_core_start; ++l) count_layer(l);
          for (int64_t p = 0; p < meta.loop_passes; ++p) {
            for (int64_t l = meta.loop_core_start; l < meta.loop_core_end; ++l) count_layer(l);
          }
          for (int64_t l = meta.loop_core_end; l < nlayers; ++l) count_layer(l);
        } else {
          for (int64_t l = 0; l < nlayers; ++l) count_layer(l);
        }
      } else {
        // Inkling-2 Mini default geometry when config.json is not provided.
        global_visits = 15;
        local_visits = 75;
      }

      const uint64_t g_kv_heads =
          meta.num_key_value_heads > 0 ? static_cast<uint64_t>(meta.num_key_value_heads) : 8ULL;
      const uint64_t l_kv_heads =
          meta.swa_num_key_value_heads > 0 ? static_cast<uint64_t>(meta.swa_num_key_value_heads) : g_kv_heads;
      const uint64_t g_hdim = meta.head_dim > 0 ? static_cast<uint64_t>(meta.head_dim) : 128ULL;
      const uint64_t l_hdim = meta.swa_head_dim > 0 ? static_cast<uint64_t>(meta.swa_head_dim) : g_hdim;
      const uint64_t swa_win = meta.sliding_window > 0 ? static_cast<uint64_t>(meta.sliding_window) : 1024ULL;
      const uint64_t hidden = meta.hidden_size > 0 ? static_cast<uint64_t>(meta.hidden_size) : 2880ULL;

      const uint64_t g_kv_local = std::max<uint64_t>(1ULL, g_kv_heads / tp);
      const uint64_t l_kv_local = std::max<uint64_t>(1ULL, l_kv_heads / tp);
      const double scale = quant_scale(kvq);

      const uint64_t global_bf16_bpt = global_visits * 2ULL * g_kv_local * g_hdim * 2ULL;
      out.bytes_per_token = static_cast<uint64_t>(std::llround(static_cast<double>(global_bf16_bpt) * scale));

      const uint64_t global_ring = align_up_u64(ctx, 64ULL);
      const uint64_t prompt_rows = std::min<uint64_t>(ctx, 2048ULL);
      const uint64_t local_ring = align_up_u64(swa_win + prompt_rows - 1ULL, 64ULL);
      // Sliding-window KV rings stay BF16 even when global KV uses Q4 Hadamard.
      const uint64_t local_kv_bytes = local_visits * local_ring * 2ULL * l_kv_local * l_hdim * 2ULL;

      const uint64_t total_visits = global_visits + local_visits;
      const uint64_t conv_bytes = total_visits * 3ULL * (2ULL * l_kv_local * l_hdim + 2ULL * hidden) * sizeof(float);

      out.fixed_bytes_per_slot = local_kv_bytes + conv_bytes;
      // Inkling-2 continuous batching partitions the single global KV ring zero-copy across `slots`
      // (`slot_ctx = max_ctx / slots`), replicating only sliding-window KV + conv state per slot.
      out.total_kv_bytes = slots * out.fixed_bytes_per_slot + out.bytes_per_token * global_ring;
      break;
    }
  }

  return out;
}

int round_down_ctx(uint64_t raw_ctx) noexcept {
  const uint64_t clamped = std::min<uint64_t>(raw_ctx, static_cast<uint64_t>(std::numeric_limits<int>::max()));
  if (clamped >= 4096ULL) {
    return static_cast<int>((clamped / 1024ULL) * 1024ULL);
  }
  if (clamped >= 256ULL) {
    return static_cast<int>((clamped / 256ULL) * 256ULL);
  }
  return static_cast<int>(clamped);
}

}  // namespace

const char* plan_arch_name(PlanArch arch) noexcept {
  switch (arch) {
    case PlanArch::Auto: return "auto";
    case PlanArch::Qwen4: return "qwen4";
    case PlanArch::Glm5: return "glm5";
    case PlanArch::Dsv41: return "dsv41";
    case PlanArch::Inkling2: return "inkling2";
  }
  return "auto";
}

bool parse_plan_arch(const std::string& s, PlanArch& out) noexcept {
  const std::string low = to_lower_ascii(s);
  if (low == "auto" || low.empty()) { out = PlanArch::Auto; return true; }
  if (low == "qwen4" || low == "qwen3.5" || low == "qwen3_5") { out = PlanArch::Qwen4; return true; }
  if (low == "glm5" || low == "glm-5" || low == "glm5_next") { out = PlanArch::Glm5; return true; }
  if (low == "dsv41" || low == "deepseek_v41" || low == "deepseek-v4.1") { out = PlanArch::Dsv41; return true; }
  if (low == "inkling2" || low == "inkling-2" || low == "inkling2_loop") { out = PlanArch::Inkling2; return true; }
  return false;
}

const char* plan_kv_quant_name(PlanKvQuant q) noexcept {
  switch (q) {
    case PlanKvQuant::Auto: return "auto";
    case PlanKvQuant::Bf16: return "bf16";
    case PlanKvQuant::Fp8: return "fp8";
    case PlanKvQuant::Q4: return "q4";
  }
  return "auto";
}

bool parse_plan_kv_quant(const std::string& s, PlanKvQuant& out) noexcept {
  const std::string low = to_lower_ascii(s);
  if (low == "auto" || low.empty()) { out = PlanKvQuant::Auto; return true; }
  if (low == "bf16" || low == "fp16" || low == "f16") { out = PlanKvQuant::Bf16; return true; }
  if (low == "fp8" || low == "f8" || low == "e4m3") { out = PlanKvQuant::Fp8; return true; }
  if (low == "q4" || low == "q4_had" || low == "int4") { out = PlanKvQuant::Q4; return true; }
  return false;
}

uint64_t query_host_available_bytes() noexcept {
#if defined(__linux__)
  std::ifstream meminfo("/proc/meminfo");
  if (meminfo) {
    std::string line;
    uint64_t mem_available_kb = 0;
    uint64_t mem_free_kb = 0;
    uint64_t buffers_kb = 0;
    uint64_t cached_kb = 0;
    while (std::getline(meminfo, line)) {
      auto parse_kb = [&](const char* prefix, uint64_t& dst) {
        const size_t n = std::char_traits<char>::length(prefix);
        if (line.compare(0, n, prefix) == 0) {
          const char* p = line.c_str() + n;
          while (*p == ' ' || *p == '\t') ++p;
          dst = std::strtoull(p, nullptr, 10);
        }
      };
      parse_kb("MemAvailable:", mem_available_kb);
      parse_kb("MemFree:", mem_free_kb);
      parse_kb("Buffers:", buffers_kb);
      parse_kb("Cached:", cached_kb);
    }
    if (mem_available_kb > 0) return mem_available_kb * kKiB;
    const uint64_t fallback_kb = mem_free_kb + buffers_kb + cached_kb;
    if (fallback_kb > 0) return fallback_kb * kKiB;
  }
  const long avail_pages = ::sysconf(_SC_AVPHYS_PAGES);
  const long page_sz = ::sysconf(_SC_PAGESIZE);
  if (avail_pages > 0 && page_sz > 0) {
    return static_cast<uint64_t>(avail_pages) * static_cast<uint64_t>(page_sz);
  }
  return 0;
#elif defined(__APPLE__)
  uint64_t total_mem = 0;
  size_t len = sizeof(total_mem);
  if (::sysctlbyname("hw.memsize", &total_mem, &len, nullptr, 0) != 0) {
    total_mem = 0;
  }

  vm_size_t page_size = 0;
  vm_statistics64_data_t vm_stat{};
  mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
  const mach_port_t host = ::mach_host_self();
  if (::host_page_size(host, &page_size) == KERN_SUCCESS &&
      ::host_statistics64(host, HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&vm_stat), &count) ==
          KERN_SUCCESS &&
      page_size > 0) {
    const uint64_t avail_pages =
        static_cast<uint64_t>(vm_stat.free_count) + static_cast<uint64_t>(vm_stat.inactive_count) +
        static_cast<uint64_t>(vm_stat.speculative_count) + static_cast<uint64_t>(vm_stat.purgeable_count);
    uint64_t avail_bytes = avail_pages * static_cast<uint64_t>(page_size);
    if (total_mem > 0 && avail_bytes > total_mem) {
      avail_bytes = total_mem;
    }
    if (avail_bytes > 0) return avail_bytes;
  }
  return total_mem;
#else
  return 0;
#endif
}

MemoryPlanResult plan_model_memory(const MemoryPlanRequest& req) {
  MemoryPlanResult res;

  const int tp_world = std::max(1, req.tp_world);
  const int tp_rank = std::clamp(req.tp_rank, 0, tp_world - 1);
  const int max_ctx = std::max(1, req.max_ctx);
  const int max_slots = std::max(1, req.max_slots);

  // 1. Query available memory (override or real OS).
  res.available_bytes =
      req.available_bytes_override > 0 ? req.available_bytes_override : query_host_available_bytes();

  // 2. Inspect metadata & disk sizes (zero allocations).
  const ParsedModelMeta meta = load_model_meta(req.model_dir);
  const RankCacheScan rank_cache = scan_dsv41_rank_cache(req.cache_dir, tp_rank, tp_world);
  res.resolved_arch = detect_arch(req, meta, rank_cache.files > 0);
  res.resolved_kv_quant =
      (req.kv_quant == PlanKvQuant::Auto) ? default_kv_quant_for(res.resolved_arch) : req.kv_quant;

  const bool separate_mtp = (res.resolved_arch == PlanArch::Inkling2);
  const DiskScan model_scan = scan_safetensors_dir(req.model_dir, separate_mtp);
  const DiskScan drafter_scan = scan_safetensors_dir(req.drafter_dir, false);
  const uint64_t drafter_disk_bytes = drafter_scan.base_safetensors_bytes;

  if (!req.cache_dir.empty() && !rank_cache.dir_exists) {
    res.error = "cache_dir does not exist: " + req.cache_dir;
    res.fits = false;
    return res;
  }
  if (!req.model_dir.empty() && !model_scan.dir_exists && rank_cache.files == 0) {
    res.error = "model_dir does not exist: " + req.model_dir;
    res.fits = false;
    return res;
  }

  // 3. Architecture-specific weight, scratch, and reserve transforms.
  switch (res.resolved_arch) {
    case PlanArch::Qwen4: {
      res.disk_weight_bytes = model_scan.base_safetensors_bytes;
      uint64_t base_weights = res.disk_weight_bytes;

      const uint64_t vocab = meta.vocab_size > 0 ? static_cast<uint64_t>(meta.vocab_size) : 248320ULL;
      const uint64_t hidden = meta.hidden_size > 0 ? static_cast<uint64_t>(meta.hidden_size) : 2048ULL;
      const uint64_t raw_embed_head = 2ULL * vocab * hidden * 2ULL;  // BF16 embed + lm_head (~2.03 GiB)
      const uint64_t raw_ple = (!meta.ple_layer_ids.empty() || !meta.loaded) ? gib_bytes(1.6) : 0ULL;

      if (!meta.has_quant_config && (req.nvfp4_dense || req.w4a16_dense)) {
        // Online BF16 -> NVFP4 (4.5 bpw = 9/32) or W4A16-dense (4.8 bpw = 0.30) quantization,
        // keeping embeddings, lm_head, norms, and PLE protected at BF16.
        const uint64_t protected_bytes = std::min<uint64_t>(base_weights / 5ULL, raw_embed_head + raw_ple);
        const uint64_t quantizable = base_weights - protected_bytes;
        const double ratio = req.nvfp4_dense ? (9.0 / 32.0) : 0.30;
        base_weights = protected_bytes + static_cast<uint64_t>(std::llround(static_cast<double>(quantizable) * ratio));
      } else if (meta.has_quant_config && (req.nvfp4_dense || req.w4a16_dense)) {
        // Pre-quantized experts with online dense projection W4A16/NVFP4 compression.
        const uint64_t dense_savings = std::min<uint64_t>(base_weights * 12ULL / 100ULL, gib_bytes(2.5));
        base_weights = (base_weights > dense_savings) ? (base_weights - dense_savings) : 0ULL;
      }

      base_weights /= static_cast<uint64_t>(tp_world);

      // On discrete GPUs (non-UMA), PLE mmap resides in host RAM unless explicitly pinned in VRAM.
      if (!req.unified_memory && !req.ple_in_vram && raw_ple > 0) {
        const uint64_t ple_offload = std::min<uint64_t>(base_weights / 5ULL, raw_ple);
        base_weights -= ple_offload;
      }

      if (req.load_vision) {
        res.vision_bytes = gib_bytes(0.83);
      }
      if (req.load_drafter) {
        if (drafter_disk_bytes > 0) {
          res.drafter_bytes = drafter_disk_bytes;
        } else {
          res.drafter_bytes = gib_bytes(0.75);
        }
      }

      res.weight_bytes = base_weights + res.vision_bytes + res.drafter_bytes;
      res.scratch_bytes = gib_bytes(1.5) + static_cast<uint64_t>(max_slots - 1) * (64ULL * kMiB);
      res.reserve_bytes = req.reserve_bytes_override > 0 ? req.reserve_bytes_override : (4ULL * kGiB);
      break;
    }

    case PlanArch::Glm5: {
      res.disk_weight_bytes = model_scan.base_safetensors_bytes;
      uint64_t per_rank = res.disk_weight_bytes / static_cast<uint64_t>(tp_world);
      if (req.w8a16_dense) {
        const uint64_t savings = gib_bytes(3.75);
        per_rank = (per_rank > savings) ? (per_rank - savings) : 0ULL;
      }
      if (req.load_drafter) {
        res.drafter_bytes = drafter_disk_bytes;
      }
      res.weight_bytes = per_rank + res.drafter_bytes;
      res.scratch_bytes = gib_bytes(1.8);
      res.reserve_bytes = req.reserve_bytes_override > 0 ? req.reserve_bytes_override : (4ULL * kGiB);
      break;
    }

    case PlanArch::Dsv41: {
      if (rank_cache.files > 0) {
        // Exact per-rank cache file size (`rank{r}of{w}-*.bin`), already sharded for this rank.
        res.disk_weight_bytes = rank_cache.bytes;
        res.weight_bytes = rank_cache.bytes;
      } else {
        res.disk_weight_bytes = model_scan.base_safetensors_bytes;
        res.weight_bytes = res.disk_weight_bytes / static_cast<uint64_t>(tp_world);
      }
      if (req.load_drafter) {
        res.drafter_bytes = drafter_disk_bytes;
      }
      res.weight_bytes += res.drafter_bytes;
      res.scratch_bytes = gib_bytes(3.5);
      res.reserve_bytes = req.reserve_bytes_override > 0 ? req.reserve_bytes_override : (4ULL * kGiB);
      break;
    }

    case PlanArch::Inkling2:
    case PlanArch::Auto: {
      const uint64_t base_disk = model_scan.base_safetensors_bytes;
      res.disk_weight_bytes = base_disk + (req.load_drafter ? model_scan.mtp_safetensors_bytes : 0ULL);

      // In Inkling-2 MoE, ~80% of base checkpoint bytes are TP-sharded experts and ~20% are
      // replicated attention/embeddings/norms. When tp_world == 1, per_rank == base_disk exactly.
      uint64_t per_rank = base_disk;
      if (tp_world > 1) {
        const uint64_t replicated = base_disk / 5ULL;
        const uint64_t experts = base_disk - replicated;
        per_rank = replicated + (experts / static_cast<uint64_t>(tp_world));
      }

      if (req.q8_attn) {
        const uint64_t savings = gib_bytes(3.8);
        per_rank = (per_rank > savings) ? (per_rank - savings) : 0ULL;
      }

      if (req.load_drafter) {
        if (drafter_disk_bytes > 0) {
          res.drafter_bytes = drafter_disk_bytes;
        } else if (model_scan.has_mtp_safetensors) {
          res.drafter_bytes = (model_scan.mtp_safetensors_bytes >= 64ULL * kMiB)
                                  ? model_scan.mtp_safetensors_bytes
                                  : gib_bytes(0.9);
        } else {
          res.drafter_bytes = gib_bytes(0.9);
        }
      }

      res.weight_bytes = per_rank + res.drafter_bytes;
      res.scratch_bytes = gib_bytes(1.5);
      res.reserve_bytes = req.reserve_bytes_override > 0 ? req.reserve_bytes_override : (3ULL * kGiB);
      break;
    }
  }

  if (res.disk_weight_bytes == 0 && (!req.model_dir.empty() || !req.cache_dir.empty())) {
    res.error = "no model weights found on disk";
    if (!req.model_dir.empty()) res.error += " (model_dir=" + req.model_dir + ")";
    if (!req.cache_dir.empty()) res.error += " (cache_dir=" + req.cache_dir + ")";
    res.fits = false;
    return res;
  }

  // 4. Compute KV + recurrent state bytes.
  const KvCalc kv = compute_kv_for_arch(res.resolved_arch, meta, res.resolved_kv_quant, tp_world, max_ctx, max_slots);
  res.kv_bytes_per_token = kv.bytes_per_token;
  res.kv_fixed_bytes_per_slot = kv.fixed_bytes_per_slot;
  res.kv_bytes = kv.total_kv_bytes;

  // 5. Totals, headroom, and fit verdict.
  res.total_required_bytes = res.weight_bytes + res.kv_bytes + res.scratch_bytes + res.reserve_bytes;
  res.fits = (res.total_required_bytes <= res.available_bytes);

  // Safe signed subtraction without overflow.
  if (res.available_bytes >= res.total_required_bytes) {
    const uint64_t diff = res.available_bytes - res.total_required_bytes;
    res.headroom_bytes = (diff > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()))
                             ? std::numeric_limits<int64_t>::max()
                             : static_cast<int64_t>(diff);
  } else {
    const uint64_t deficit = res.total_required_bytes - res.available_bytes;
    res.headroom_bytes = (deficit > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()))
                             ? std::numeric_limits<int64_t>::min()
                             : -static_cast<int64_t>(deficit);
  }

  // 6. Actionable recommendation string.
  if (res.fits) {
    std::ostringstream ok;
    ok << "OK (" << format_gib(static_cast<uint64_t>(res.headroom_bytes)) << " free headroom above "
       << format_gib(res.reserve_bytes) << " reserve)";
    res.recommendation = ok.str();
  } else {
    const uint64_t fixed_non_kv = res.weight_bytes + res.scratch_bytes + res.reserve_bytes;
    const uint64_t deficit = res.total_required_bytes - res.available_bytes;
    std::vector<std::string> suggestions;

    // (a) Check if a more compact KV quantization mode makes the exact requested ctx/slots fit.
    auto try_kv_quant = [&](PlanKvQuant cand) -> bool {
      if (cand == res.resolved_kv_quant) return false;
      const KvCalc alt = compute_kv_for_arch(res.resolved_arch, meta, cand, tp_world, max_ctx, max_slots);
      if (fixed_non_kv + alt.total_kv_bytes <= res.available_bytes) {
        const uint64_t hr = res.available_bytes - (fixed_non_kv + alt.total_kv_bytes);
        res.recommended_kv_quant = cand;
        std::ostringstream s;
        s << "use --kv-quant " << plan_kv_quant_name(cand) << " (fits with " << format_gib(hr) << " headroom)";
        suggestions.push_back(s.str());
        return true;
      }
      return false;
    };

    if (res.resolved_arch == PlanArch::Inkling2) {
      try_kv_quant(PlanKvQuant::Q4);
    } else if ((res.resolved_arch == PlanArch::Qwen4 || res.resolved_arch == PlanArch::Glm5) &&
               res.resolved_kv_quant == PlanKvQuant::Bf16) {
      try_kv_quant(PlanKvQuant::Fp8);
    }

    // (b) Check max_ctx / max_slots reductions if non-KV fits in available memory.
    if (res.available_bytes > fixed_non_kv) {
      const uint64_t kv_budget = res.available_bytes - fixed_non_kv;
      const uint64_t fixed_slots_bytes = res.kv_fixed_bytes_per_slot * static_cast<uint64_t>(max_slots);
      if (kv_budget > fixed_slots_bytes && res.kv_bytes_per_token > 0) {
        const uint64_t ctx_denom = (res.resolved_arch == PlanArch::Inkling2)
                                       ? res.kv_bytes_per_token
                                       : (res.kv_bytes_per_token * static_cast<uint64_t>(max_slots));
        const uint64_t raw_ctx = (kv_budget - fixed_slots_bytes) / ctx_denom;
        const int rec_ctx = round_down_ctx(raw_ctx);
        if (rec_ctx >= 256 && rec_ctx < max_ctx) {
          res.recommended_max_ctx = rec_ctx;
          std::ostringstream s;
          s << "reduce --max-ctx " << rec_ctx;
          suggestions.push_back(s.str());
        }
      }
      if (max_slots > 1) {
        const uint64_t per_slot = res.kv_bytes / static_cast<uint64_t>(max_slots);
        if (per_slot > 0) {
          const int rec_slots = static_cast<int>(kv_budget / per_slot);
          if (rec_slots >= 1 && rec_slots < max_slots) {
            res.recommended_max_slots = rec_slots;
            std::ostringstream s;
            s << "reduce --max-slots " << rec_slots;
            suggestions.push_back(s.str());
          }
        }
      }
    }

    // (c) Architecture-specific weight quantization / TP savings.
    if (res.resolved_arch == PlanArch::Glm5 && !req.w8a16_dense) {
      suggestions.push_back("enable --w8a16-dense (saves ~3.75 GiB/rank)");
    } else if (res.resolved_arch == PlanArch::Inkling2 && !req.q8_attn) {
      suggestions.push_back("enable --q8-attn (saves ~3.80 GiB/rank)");
    } else if (res.resolved_arch == PlanArch::Qwen4 && !req.nvfp4_dense && !req.w4a16_dense) {
      suggestions.push_back("enable --w4a16-dense");
    }

    if (fixed_non_kv > res.available_bytes) {
      std::ostringstream s;
      s << "weights+scratch+reserve alone exceed budget by " << format_gib(fixed_non_kv - res.available_bytes)
        << "; increase --tp-world " << (tp_world * 2);
      suggestions.push_back(s.str());
    }

    std::ostringstream rec;
    rec << "OOM by " << format_gib(deficit) << " — ";
    if (suggestions.empty()) {
      rec << "reduce --max-ctx / --max-slots or increase --tp-world " << (tp_world * 2);
    } else {
      for (size_t idx = 0; idx < suggestions.size(); ++idx) {
        if (idx > 0) rec << "; or ";
        rec << suggestions[idx];
      }
    }
    res.recommendation = rec.str();
  }

  return res;
}

std::string MemoryPlanResult::format_human_report() const {
  std::ostringstream oss;
  oss << "=== Pre-Load Memory Plan (" << plan_arch_name(resolved_arch) << ", kv="
      << plan_kv_quant_name(resolved_kv_quant) << ") ===\n";
  if (!error.empty()) {
    oss << "  Error:           " << error << "\n";
    return oss.str();
  }
  oss << "  Weights:         " << std::setw(10) << format_gib(weight_bytes);
  if (vision_bytes > 0 || drafter_bytes > 0) {
    oss << " (";
    bool first = true;
    if (vision_bytes > 0) {
      oss << "vision=" << format_gib(vision_bytes);
      first = false;
    }
    if (drafter_bytes > 0) {
      if (!first) oss << ", ";
      oss << "drafter=" << format_gib(drafter_bytes);
    }
    oss << ")";
  }
  oss << "\n";
  oss << "  KV + State:      " << std::setw(10) << format_gib(kv_bytes) << " ("
      << std::fixed << std::setprecision(2) << (static_cast<double>(kv_bytes_per_token) / 1024.0)
      << " KiB/tok)\n";
  oss << "  Scratch/Work:    " << std::setw(10) << format_gib(scratch_bytes) << "\n";
  oss << "  OS Reserve:      " << std::setw(10) << format_gib(reserve_bytes) << "\n";
  oss << "  ----------------------------------------\n";
  oss << "  Total Required:  " << std::setw(10) << format_gib(total_required_bytes) << "\n";
  oss << "  Available Mem:   " << std::setw(10) << format_gib(available_bytes) << "\n";
  oss << "  Headroom:        " << std::setw(10) << format_signed_gib(headroom_bytes) << "\n";
  oss << "  Verdict:         " << (fits ? "FIT" : "FAIL (OOM RISK)") << "\n";
  if (!recommendation.empty()) {
    oss << "  Recommendation:  " << recommendation << "\n";
  }
  return oss.str();
}

}  // namespace bf
