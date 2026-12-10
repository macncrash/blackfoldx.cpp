#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace bf {

class SafetensorsStore;

struct DecodedImageRgb {
  int width = 0;
  int height = 0;
  std::vector<uint8_t> rgb;  // height * width * 3
};

// Decodes PNG/JPEG/BMP/GIF/TGA bytes into interleaved RGB8.
bool decode_image_to_rgb(const uint8_t* data, size_t len, DecodedImageRgb& out, std::string& err);

// Smart-resizes RGB image to (dst_h, dst_w) multiples of patch_size * merge_size (32),
// normalizes (x/255 - 0.5)/0.5, and packs [N, 1536] BF16 patches in 2x2 merge-block order
// (C=3, T=2 duplicated frame, pH=16, pW=16), along with grid_h, grid_w, and (row, col) coords.
struct PackedVisionPatches {
  int grid_h = 0;
  int grid_w = 0;
  int merged_h = 0;
  int merged_w = 0;
  std::vector<uint16_t> patches_bf16;  // [grid_h * grid_w, 1536]
  std::vector<int32_t> patch_rc;       // [grid_h * grid_w, 2] (row, col)
};

bool preprocess_qwen4_image(const DecodedImageRgb& img, int max_pixels, PackedVisionPatches& out,
                            std::string& err);

struct EncodedImage {
  int grid_h = 0;
  int grid_w = 0;
  int merged_h = 0;
  int merged_w = 0;
  std::vector<uint16_t> embeds_bf16;  // [merged_h * merged_w, 2048]
};

#ifdef BLACKFOLD_HAS_CUDA
class Qwen4VisionEncoder {
 public:
  Qwen4VisionEncoder();
  ~Qwen4VisionEncoder();
  Qwen4VisionEncoder(const Qwen4VisionEncoder&) = delete;
  Qwen4VisionEncoder& operator=(const Qwen4VisionEncoder&) = delete;

  // Returns true if visual weights were found and loaded (or not present -> loaded() == false).
  bool load(const SafetensorsStore& store, std::string& err);
  bool is_loaded() const;
  size_t device_bytes() const;

  // Encodes raw PNG/JPEG/BMP bytes into [merged_h * merged_w, 2048] BF16 embeddings.
  bool encode_image_bytes(const uint8_t* data, size_t len, EncodedImage& out, std::string& err);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
#endif

}  // namespace bf
