#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace bf {

enum class LayerMixer : uint8_t {
  GatedDeltaNet = 0,     // linear_attn (30 layers)
  IndexedAttention = 1,  // self_attn / QSA (10 layers: 3, 7, ..., 39)
};

enum class WeightQuant : uint8_t {
  BF16 = 0,
  W8A16_INT8 = 1,
  NVFP4_W4A16 = 2,
  FP8_E4M3 = 3,
};

// Exact Qwen4-35B-A3B geometry derived from checkpoint headers.
struct Qwen4_35B_A3B_Config {
  static constexpr uint32_t kNumLayers = 40;
  static constexpr uint32_t kGdnLayers = 30;
  static constexpr uint32_t kQsaLayers = 10;
  static constexpr uint32_t kPleLayerIndex = 1;

  static constexpr uint32_t kHidden = 2048;
  static constexpr uint32_t kVocab = 248320;
  static constexpr uint32_t kStreams = 4;
  static constexpr uint32_t kWide = kHidden * kStreams;  // 8192
  static constexpr uint32_t kHcLowrank = 256;

  // MoE geometry
  static constexpr uint32_t kNumExperts = 256;
  static constexpr uint32_t kTopK = 8;
  static constexpr uint32_t kMoeIntermediate = 512;
  static constexpr uint32_t kSharedIntermediate = 512;

  // GDN (linear_attn) geometry
  static constexpr uint32_t kGdnValueHeads = 32;
  static constexpr uint32_t kGdnHeadDim = 128;
  static constexpr uint32_t kGdnConvWidth = 4;
  static constexpr uint32_t kGdnQkvOut = 8192;
  static constexpr uint32_t kGdnZOut = 4096;

  // QSA (indexed_attention) geometry
  static constexpr uint32_t kQsaKvHeads = 2;
  static constexpr uint32_t kQsaHeadDim = 256;
  static constexpr uint32_t kQsaIndexHeadDim = 128;
  static constexpr uint32_t kQsaIndexProjOut = 640;

  // PLE N-gram table geometry
  static constexpr uint32_t kPleNgramHeads = 16;
  static constexpr uint32_t kPleHeadDim = 128;

  static constexpr LayerMixer layer_mixer(uint32_t layer) noexcept {
    return ((layer % 4u) == 3u) ? LayerMixer::IndexedAttention : LayerMixer::GatedDeltaNet;
  }

  static constexpr bool has_ple(uint32_t layer) noexcept { return layer == kPleLayerIndex; }

  // FP32 GDN recurrent state bytes across all 30 linear_attn layers (~62.9 MB).
  static constexpr size_t gdn_state_bytes() noexcept {
    return static_cast<size_t>(kGdnLayers) * kGdnValueHeads * kGdnHeadDim * kGdnHeadDim *
           sizeof(float);
  }
};

// Supported Blackwell targets.
enum class BlackwellTarget : uint16_t {
  SM120_RTX_PRO_6000 = 1200,  // 96 GB GDDR7 (~1.8 TB/s); PLE resident in VRAM
  SM121_GB10_SPARK = 1210,    // 128 GB unified LPDDR5X (273 GB/s); PLE mmap + HostRegister
};

}  // namespace bf
