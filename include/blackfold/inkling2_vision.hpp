#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "blackfold/inkling2_config.hpp"

namespace bf {
class SafetensorsStore;
}

namespace bf::inkling2 {

// Official Inkling-2 image placeholder token ID (<|image_placeholder|>) and marker.
inline constexpr int32_t kImageTokenId = 200054;
inline constexpr uint32_t kVisionDefaultMaxTokens = 1024;

struct EncodedInkling2Image {
  uint32_t rows = 0;  // 40-pixel grid rows
  uint32_t cols = 0;  // 40-pixel grid cols
  uint32_t tokens() const { return rows * cols; }
  uint32_t hidden_size = 0;
  std::vector<uint16_t> embeds_bf16;  // [tokens(), hidden_size] BF16
};

#ifdef BLACKFOLD_HAS_CUDA
class Inkling2VisionEncoder {
 public:
  Inkling2VisionEncoder();
  ~Inkling2VisionEncoder();
  Inkling2VisionEncoder(const Inkling2VisionEncoder&) = delete;
  Inkling2VisionEncoder& operator=(const Inkling2VisionEncoder&) = delete;

  // Loads model.visual.* BF16 tensors if present. Returns true if loaded OR if no visual
  // tensors exist (check is_loaded() to see if vision is active).
  bool load(const bf::SafetensorsStore& store, const Inkling2Config& cfg,
            uint32_t max_tokens, std::string& err);
  void unload();

  bool is_loaded() const;
  size_t device_bytes() const;

  // Decodes PNG/JPEG/BMP/GIF bytes and runs the 23-layer BF16 ViT + 2x2 merger projector.
  bool encode_image_bytes(const uint8_t* data, size_t len, EncodedInkling2Image& out,
                          std::string& err);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
#endif

}  // namespace bf::inkling2
