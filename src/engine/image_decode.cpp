#include "blackfold/qwen4_vision.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wunused-but-set-variable"
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#endif
#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_STDIO
#include "stb_image.h"
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif

namespace bf {
namespace {

inline uint16_t float_to_bf16_rne(float f) noexcept {
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
    return static_cast<uint16_t>((u >> 16) | 0x0040u);
  }
  const uint32_t lsb = (u >> 16) & 1u;
  u += 0x7FFFu + lsb;
  return static_cast<uint16_t>(u >> 16);
}

void smart_resize_dims(int h, int w, int factor, int min_pixels, int max_pixels, int& out_h,
                       int& out_w) {
  int h_bar = std::max(factor, static_cast<int>(std::llround(static_cast<double>(h) / factor)) * factor);
  int w_bar = std::max(factor, static_cast<int>(std::llround(static_cast<double>(w) / factor)) * factor);
  const double cur = static_cast<double>(h_bar) * static_cast<double>(w_bar);
  if (cur > static_cast<double>(max_pixels)) {
    const double beta = std::sqrt((static_cast<double>(h) * static_cast<double>(w)) /
                                  static_cast<double>(max_pixels));
    h_bar = std::max(factor, static_cast<int>(std::floor(static_cast<double>(h) / beta / factor)) * factor);
    w_bar = std::max(factor, static_cast<int>(std::floor(static_cast<double>(w) / beta / factor)) * factor);
  } else if (cur < static_cast<double>(min_pixels)) {
    const double beta = std::sqrt(static_cast<double>(min_pixels) /
                                  (static_cast<double>(h) * static_cast<double>(w)));
    h_bar = std::max(factor, static_cast<int>(std::ceil(static_cast<double>(h) * beta / factor)) * factor);
    w_bar = std::max(factor, static_cast<int>(std::ceil(static_cast<double>(w) * beta / factor)) * factor);
  }
  out_h = h_bar;
  out_w = w_bar;
}

}  // namespace

bool decode_image_to_rgb(const uint8_t* data, size_t len, DecodedImageRgb& out, std::string& err) {
  if (!data || len == 0 || len > 64u * 1024u * 1024u) {
    err = "invalid image payload size";
    return false;
  }
  int w = 0, h = 0, comp = 0;
  unsigned char* pixels =
      stbi_load_from_memory(data, static_cast<int>(len), &w, &h, &comp, /*req_comp=*/3);
  if (!pixels || w <= 0 || h <= 0) {
    const char* reason = stbi_failure_reason();
    err = std::string("image decode failed: ") + (reason ? reason : "unknown");
    if (pixels) stbi_image_free(pixels);
    return false;
  }
  out.width = w;
  out.height = h;
  out.rgb.assign(pixels, pixels + static_cast<size_t>(w) * static_cast<size_t>(h) * 3u);
  stbi_image_free(pixels);
  return true;
}

bool preprocess_qwen4_image(const DecodedImageRgb& img, int max_pixels, PackedVisionPatches& out,
                            std::string& err) {
  if (img.width <= 0 || img.height <= 0 ||
      img.rgb.size() < static_cast<size_t>(img.width) * static_cast<size_t>(img.height) * 3u) {
    err = "invalid decoded RGB image";
    return false;
  }
  constexpr int kPatch = 16;
  constexpr int kMerge = 2;
  constexpr int kFactor = kPatch * kMerge;  // 32
  constexpr int kMinPixels = 65536;
  const int cap_pixels = max_pixels > kMinPixels ? max_pixels : 1048576;

  int dst_h = 0, dst_w = 0;
  smart_resize_dims(img.height, img.width, kFactor, kMinPixels, cap_pixels, dst_h, dst_w);

  // Bilinear resize to [dst_h, dst_w, 3] float normalized to [-1, 1] ((x/255 - 0.5) / 0.5).
  std::vector<float> norm(static_cast<size_t>(dst_h) * static_cast<size_t>(dst_w) * 3u);
  const float scale_y = static_cast<float>(img.height) / static_cast<float>(dst_h);
  const float scale_x = static_cast<float>(img.width) / static_cast<float>(dst_w);
  for (int y = 0; y < dst_h; ++y) {
    float fy = (static_cast<float>(y) + 0.5f) * scale_y - 0.5f;
    fy = std::clamp(fy, 0.0f, static_cast<float>(img.height - 1));
    const int y0 = static_cast<int>(std::floor(fy));
    const int y1 = std::min(y0 + 1, img.height - 1);
    const float wy = fy - static_cast<float>(y0);
    for (int x = 0; x < dst_w; ++x) {
      float fx = (static_cast<float>(x) + 0.5f) * scale_x - 0.5f;
      fx = std::clamp(fx, 0.0f, static_cast<float>(img.width - 1));
      const int x0 = static_cast<int>(std::floor(fx));
      const int x1 = std::min(x0 + 1, img.width - 1);
      const float wx = fx - static_cast<float>(x0);
      const size_t i00 = (static_cast<size_t>(y0) * img.width + x0) * 3u;
      const size_t i01 = (static_cast<size_t>(y0) * img.width + x1) * 3u;
      const size_t i10 = (static_cast<size_t>(y1) * img.width + x0) * 3u;
      const size_t i11 = (static_cast<size_t>(y1) * img.width + x1) * 3u;
      const size_t o = (static_cast<size_t>(y) * dst_w + x) * 3u;
      for (int c = 0; c < 3; ++c) {
        const float v00 = static_cast<float>(img.rgb[i00 + c]);
        const float v01 = static_cast<float>(img.rgb[i01 + c]);
        const float v10 = static_cast<float>(img.rgb[i10 + c]);
        const float v11 = static_cast<float>(img.rgb[i11 + c]);
        const float v0 = v00 + wx * (v01 - v00);
        const float v1 = v10 + wx * (v11 - v10);
        const float v = v0 + wy * (v1 - v0);
        norm[o + c] = (v / 255.0f - 0.5f) / 0.5f;
      }
    }
  }

  const int gh = dst_h / kPatch;
  const int gw = dst_w / kPatch;
  const int mh = gh / kMerge;
  const int mw = gw / kMerge;
  const int n_patches = gh * gw;
  constexpr int kPatchDim = 3 * 2 * kPatch * kPatch;  // 1536: [C=3, T=2, pH=16, pW=16]

  out.grid_h = gh;
  out.grid_w = gw;
  out.merged_h = mh;
  out.merged_w = mw;
  out.patches_bf16.resize(static_cast<size_t>(n_patches) * kPatchDim);
  out.patch_rc.resize(static_cast<size_t>(n_patches) * 2u);

  // Merge-block ordering: (bh, bw, ih, iw) so every 4 consecutive patches form one 2x2 merge cell.
  int p = 0;
  for (int bh = 0; bh < mh; ++bh) {
    for (int bw = 0; bw < mw; ++bw) {
      for (int ih = 0; ih < kMerge; ++ih) {
        for (int iw = 0; iw < kMerge; ++iw) {
          const int gr = bh * kMerge + ih;
          const int gc = bw * kMerge + iw;
          out.patch_rc[static_cast<size_t>(p) * 2u + 0] = gr;
          out.patch_rc[static_cast<size_t>(p) * 2u + 1] = gc;
          uint16_t* dst = out.patches_bf16.data() + static_cast<size_t>(p) * kPatchDim;
          for (int c = 0; c < 3; ++c) {
            for (int t = 0; t < 2; ++t) {
              for (int py = 0; py < kPatch; ++py) {
                const int iy = gr * kPatch + py;
                for (int px = 0; px < kPatch; ++px) {
                  const int ix = gc * kPatch + px;
                  const float val = norm[(static_cast<size_t>(iy) * dst_w + ix) * 3u + c];
                  const int idx = ((c * 2 + t) * kPatch + py) * kPatch + px;
                  dst[idx] = float_to_bf16_rne(val);
                }
              }
            }
          }
          ++p;
        }
      }
    }
  }
  return true;
}

}  // namespace bf
