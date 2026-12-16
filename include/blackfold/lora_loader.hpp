// Lightweight HuggingFace PEFT LoRA adapter config parser & key matcher.
// Reads `adapter_config.json` (`r`, `lora_alpha`) and maps standard PEFT tensor names
// in `adapter_model.safetensors` onto Qwen4 layer projection targets.
// Zero CUDA headers required — 100% unit-testable on macOS and Linux.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <string_view>

namespace bf {

struct PeftLoraConfig {
  int rank = 0;
  float lora_alpha = 0.0f;

  float scale() const noexcept {
    return (rank > 0) ? (lora_alpha / static_cast<float>(rank)) : 0.0f;
  }
};

namespace lora_detail {

inline bool parse_json_number_field(std::string_view json, std::string_view key, double& out) {
  const std::string needle = "\"" + std::string(key) + "\"";
  size_t pos = json.find(needle);
  while (pos != std::string_view::npos) {
    size_t colon = json.find(':', pos + needle.size());
    if (colon == std::string_view::npos) return false;
    size_t p = colon + 1;
    while (p < json.size() && (json[p] == ' ' || json[p] == '\t' || json[p] == '\n' || json[p] == '\r')) {
      ++p;
    }
    if (p < json.size() && (json[p] == '-' || (json[p] >= '0' && json[p] <= '9'))) {
      char* end = nullptr;
      std::string tail(json.substr(p, std::min<size_t>(32, json.size() - p)));
      const double v = std::strtod(tail.c_str(), &end);
      if (end != tail.c_str() && std::isfinite(v)) {
        out = v;
        return true;
      }
    }
    pos = json.find(needle, pos + needle.size());
  }
  return false;
}

}  // namespace lora_detail

inline bool load_peft_lora_config(const std::string& lora_dir, PeftLoraConfig& out,
                                  std::string& err) {
  const std::string path = lora_dir + "/adapter_config.json";
  std::ifstream f(path);
  if (!f.is_open()) {
    err = "cannot open LoRA config: " + path;
    return false;
  }
  std::ostringstream ss;
  ss << f.rdbuf();
  const std::string text = ss.str();

  double r_val = 0.0, alpha_val = 0.0;
  if (!lora_detail::parse_json_number_field(text, "r", r_val) || r_val <= 0.0) {
    err = "adapter_config.json missing valid positive 'r'";
    return false;
  }
  if (!lora_detail::parse_json_number_field(text, "lora_alpha", alpha_val)) {
    alpha_val = r_val;  // default scale = 1.0 when lora_alpha omitted
  }
  out.rank = static_cast<int>(std::llround(r_val));
  out.lora_alpha = static_cast<float>(alpha_val);
  return true;
}

// Convert FP32/FP16/BF16 safetensors buffer to BF16 bit patterns for LoraAdapterWeight.
inline uint16_t lora_f32_to_bf16(float x) noexcept {
  uint32_t u = 0;
  std::memcpy(&u, &x, sizeof(u));
  u += 0x7FFFu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}

inline uint16_t lora_f16_to_bf16(uint16_t h) noexcept {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  const uint32_t exp = (h >> 10) & 0x1Fu;
  const uint32_t mant = h & 0x3FFu;
  uint32_t bits = 0;
  if (exp == 0) {
    if (mant == 0) {
      bits = sign;
    } else {
      int32_t e = -14;
      uint32_t m = mant;
      while ((m & 0x400u) == 0) {
        m <<= 1;
        --e;
      }
      m &= 0x3FFu;
      bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
    }
  } else if (exp == 31) {
    bits = sign | 0x7F800000u | (mant << 13);
  } else {
    bits = sign | ((exp - 15 + 127) << 23) | (mant << 13);
  }
  float f = 0.0f;
  std::memcpy(&f, &bits, sizeof(f));
  return lora_f32_to_bf16(f);
}

// Candidate PEFT key prefixes for a given Qwen4 layer projection suffix, e.g.
// suffix = "layers.0.self_attn.q_proj" -> tries:
//   "base_model.model.model.language_model.layers.0.self_attn.q_proj"
//   "base_model.model.model.layers.0.self_attn.q_proj"
//   "model.language_model.layers.0.self_attn.q_proj"
//   "model.layers.0.self_attn.q_proj"
template <typename Finder>
inline bool find_peft_lora_pair(Finder&& find_tensor, const std::string& suffix,
                                std::string& key_a_out, std::string& key_b_out) {
  static constexpr const char* kPrefixes[4] = {
      "base_model.model.model.language_model.",
      "base_model.model.model.",
      "model.language_model.",
      "model.",
  };
  static constexpr const char* kASuffixes[2] = {".lora_A.weight", ".lora_A.default.weight"};
  static constexpr const char* kBSuffixes[2] = {".lora_B.weight", ".lora_B.default.weight"};
  for (const char* pre : kPrefixes) {
    for (int s = 0; s < 2; ++s) {
      std::string ka = std::string(pre) + suffix + kASuffixes[s];
      std::string kb = std::string(pre) + suffix + kBSuffixes[s];
      if (find_tensor(ka) && find_tensor(kb)) {
        key_a_out = std::move(ka);
        key_b_out = std::move(kb);
        return true;
      }
    }
  }
  return false;
}

}  // namespace bf
