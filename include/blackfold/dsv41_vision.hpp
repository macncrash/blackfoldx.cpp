#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace bf {
class SafetensorsStore;
}

namespace bf::dsv41 {

constexpr int32_t kDefaultImageTokenId = 129264;
constexpr int kVisionMaxTokens = 1024;

// Encoded image span ready to inject into DeepSeek-V4.1-Flash embeddings.
// Every token in [start, start + num_tokens) carries image_token_id (129264) in prompt_ids;
// embeds_bf16 holds the full [num_tokens, hidden] BF16 span including:
//   [IMAGE_START] + ([IMAGE] * n_llm_w + [IMAGE_NEW_LINE]) * n_llm_h + [IMAGE_END]
struct Dsv41ImageSpan {
  uint32_t start = 0;
  uint32_t num_tokens = 0;
  std::vector<uint16_t> embeds_bf16;  // [num_tokens * hidden]
};

struct EncodedDsv41Image {
  int n_vit_h = 0;
  int n_vit_w = 0;
  int n_llm_h = 0;
  int n_llm_w = 0;
  int num_tokens = 0;                 // n_llm_h * (n_llm_w + 1) + 2
  std::vector<uint16_t> embeds_bf16;  // [num_tokens * hidden]
};

#ifdef BLACKFOLD_HAS_CUDA
// DeepSeek-V4.1-Flash native BF16 Vision Tower:
//   PatchEmbed(14x14) -> 32-layer ViT (dim=1024, 16 heads, 2D split-half RoPE, RMSNorm, SwiGLU)
//   -> RMSNorm -> 3x3 Aligner (unfold -> Linear(9216, 5120) -> GELU -> Linear(5120, 5120))
//   -> [image_start, row-major aligner tokens + image_newline, image_end].
class Dsv41VisionEncoder {
 public:
  Dsv41VisionEncoder();
  ~Dsv41VisionEncoder();
  Dsv41VisionEncoder(const Dsv41VisionEncoder&) = delete;
  Dsv41VisionEncoder& operator=(const Dsv41VisionEncoder&) = delete;

  // Loads vision weights from an already-opened SafetensorsStore.
  // Returns true even if the checkpoint has no vision weights (is_loaded() stays false).
  bool load(const bf::SafetensorsStore& store, int llm_hidden, std::string& err);
  void unload();

  bool is_loaded() const;
  size_t device_bytes() const;

  // Encodes raw PNG/JPEG/BMP/GIF/TGA bytes into a complete [num_tokens, hidden] BF16 span.
  bool encode_image_bytes(const uint8_t* data, size_t len, EncodedDsv41Image& out,
                          std::string& err);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
#endif

}  // namespace bf::dsv41
