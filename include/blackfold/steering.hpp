// Zero-copy per-request activation / residual steering (GLP / vector steering).
// Serves stock and steered model aliases from the exact same loaded weights in VRAM:
//   - Stock model name: steering_scale == 0.0 -> bit-exact stock output (zero overhead)
//   - Steered alias:    h[r, s, d] += scale * vec[layer][d] (tiny 1D BF16 vector, ~160 KB total)
// No CUDA headers required — 100% unit-testable on macOS and Linux.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

#include "blackfold/lora_loader.hpp"
#include "blackfold/qwen4_kernels.hpp"
#include "blackfold/safetensors.hpp"

namespace bf {

struct SteeringAliasSpec {
  std::string alias;
  float scale = 1.0f;
  uint32_t profile_id = 0;
};

// Parses "ALIAS" (scale=1.0) or "ALIAS=SCALE" (e.g. "Qwen4-steered=1.25", "llama:3=-0.5").
// Hard-rejects NaN, Inf, zero scale, empty alias, or malformed numeric suffix.
inline bool parse_steering_alias_spec(std::string_view spec, SteeringAliasSpec& out) {
  if (spec.empty()) return false;
  const size_t eq = spec.rfind('=');
  if (eq != std::string_view::npos) {
    if (eq == 0 || eq + 1 >= spec.size()) return false;
    const std::string_view tail = spec.substr(eq + 1);
    // Reject hex floats / whitespace-padded junk
    for (char c : tail) {
      if (c == 'x' || c == 'X' || c == ' ' || c == '\t') return false;
    }
    std::string tail_s(tail);
    char* end = nullptr;
    const double v = std::strtod(tail_s.c_str(), &end);
    if (end == tail_s.c_str() || *end != '\0' || !std::isfinite(v) || v == 0.0) {
      return false;
    }
    if (v < -64.0 || v > 64.0) return false;
    out.alias = std::string(spec.substr(0, eq));
    out.scale = static_cast<float>(v);
    return true;
  }
  out.alias = std::string(spec);
  out.scale = 1.0f;
  return true;
}

inline bool is_bf16_finite(uint16_t b) noexcept { return (b & 0x7F80u) != 0x7F80u; }
inline bool is_f16_finite(uint16_t h) noexcept { return (h & 0x7C00u) != 0x7C00u; }

// Host representation of per-layer 1D BF16 steering vectors loaded from a .safetensors file.
struct SteeringVectorsHost {
  int hidden_size = 0;
  int num_layers = 0;
  int active_layers = 0;
  uint64_t content_digest = 0;  // 64-bit FNV-1a over all loaded layer indices + BF16 bytes
  std::vector<std::vector<uint16_t>> layer_bf16;
};

inline bool load_steering_vectors_safetensors(const std::string& path, int expected_num_layers,
                                              int expected_hidden, SteeringVectorsHost& out,
                                              std::string& err) {
  if (expected_num_layers <= 0 || expected_hidden <= 0) {
    err = "invalid expected steering dimensions";
    return false;
  }
  SafetensorsStore st;
  if (!st.open(path, err)) return false;

  out = SteeringVectorsHost{};
  out.hidden_size = expected_hidden;
  out.num_layers = expected_num_layers;
  out.layer_bf16.resize(static_cast<size_t>(expected_num_layers));

  static constexpr const char* kPrefixes[5] = {
      "model.language_model.layers.",
      "model.layers.",
      "layers.",
      "steering.",
      "glp.",
  };
  static constexpr const char* kSuffixes[3] = {
      ".steering",
      ".weight",
      "",
  };

  uint64_t h = 14695981039346656037ULL;
  auto hash_bytes = [&](const void* ptr, size_t n) {
    const auto* p = static_cast<const uint8_t*>(ptr);
    for (size_t k = 0; k < n; ++k) {
      h ^= p[k];
      h *= 1099511628211ULL;
    }
  };

  for (int i = 0; i < expected_num_layers; ++i) {
    const TensorView* tv = nullptr;
    for (int p = 0; p < 5 && !tv; ++p) {
      for (int s = 0; s < 3 && !tv; ++s) {
        if (p >= 3 && s == 0) continue;
        const std::string key = std::string(kPrefixes[p]) + std::to_string(i) + kSuffixes[s];
        tv = st.find(key);
      }
    }
    if (!tv) continue;

    if (tv->shape.empty()) {
      err = "steering tensor " + tv->name + " has empty shape";
      return false;
    }
    uint64_t elems = 1;
    for (int64_t d : tv->shape) {
      if (d <= 0 || elems > static_cast<uint64_t>(expected_hidden)) {
        err = "steering tensor " + tv->name + " has invalid dimension";
        return false;
      }
      elems *= static_cast<uint64_t>(d);
    }
    if (elems != static_cast<uint64_t>(expected_hidden)) {
      err = "steering tensor " + tv->name + " has " + std::to_string(elems) +
            " elements, expected hidden_size=" + std::to_string(expected_hidden);
      return false;
    }

    const size_t elem_size = (tv->dtype == DType::F32) ? 4u
                             : ((tv->dtype == DType::BF16 || tv->dtype == DType::F16) ? 2u : 0u);
    if (elem_size == 0u) {
      err = "unsupported dtype in steering tensor " + tv->name;
      return false;
    }
    const size_t need_bytes = static_cast<size_t>(expected_hidden) * elem_size;
    if (!tv->data || tv->nbytes < need_bytes) {
      err = "truncated steering tensor " + tv->name;
      return false;
    }

    auto& dst = out.layer_bf16[static_cast<size_t>(i)];
    dst.resize(static_cast<size_t>(expected_hidden));
    if (tv->dtype == DType::BF16) {
      for (int d = 0; d < expected_hidden; ++d) {
        uint16_t raw = 0;
        std::memcpy(&raw, tv->data + static_cast<size_t>(d) * 2u, 2u);
        if (!is_bf16_finite(raw)) {
          err = "non-finite BF16 value in steering tensor " + tv->name;
          return false;
        }
        dst[static_cast<size_t>(d)] = raw;
      }
    } else if (tv->dtype == DType::F32) {
      for (int d = 0; d < expected_hidden; ++d) {
        float v = 0.0f;
        std::memcpy(&v, tv->data + static_cast<size_t>(d) * 4u, 4u);
        if (!std::isfinite(v)) {
          err = "non-finite F32 value in steering tensor " + tv->name;
          return false;
        }
        dst[static_cast<size_t>(d)] = lora_f32_to_bf16(v);
      }
    } else {
      for (int d = 0; d < expected_hidden; ++d) {
        uint16_t raw = 0;
        std::memcpy(&raw, tv->data + static_cast<size_t>(d) * 2u, 2u);
        if (!is_f16_finite(raw)) {
          err = "non-finite F16 value in steering tensor " + tv->name;
          return false;
        }
        dst[static_cast<size_t>(d)] = lora_f16_to_bf16(raw);
      }
    }
    hash_bytes(&i, sizeof(i));
    hash_bytes(dst.data(), dst.size() * sizeof(uint16_t));
    ++out.active_layers;
  }

  if (out.active_layers == 0) {
    err = "no matching steering vectors found in " + path;
    return false;
  }
  out.content_digest = (h == 0) ? 1ULL : h;
  return true;
}

namespace qwen4 {

// Adds `scale * vec_bf16[d]` into every row and HC stream of `h_inout[rows, hc_streams, hidden]`
// in-place (BF16). Uses grid.x = rows*hc_streams (supports up to 2^31-1 rows*streams!).
int launch_steering_add_bf16(uint16_t* h_inout, const uint16_t* vec_bf16, float scale, int rows,
                             int hidden, int hc_streams, Stream stream);

// Batched variant with per-row scale `d_row_scales[rows]`, allowing mixed stock (scale=0) and
// steered (scale!=0) requests inside the exact same continuous-batching step!
int launch_steering_add_batched_bf16(uint16_t* h_inout, const uint16_t* vec_bf16,
                                     const float* d_row_scales, int rows, int hidden,
                                     int hc_streams, Stream stream);

}  // namespace qwen4

}  // namespace bf
