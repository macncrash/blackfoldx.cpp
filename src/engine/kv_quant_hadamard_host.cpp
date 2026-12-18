#include "blackfold/kv_quant_hadamard.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace bf::kv {

namespace {

// Portable IEEE-754 float32 <-> float16 conversion (round-to-nearest-even).
uint16_t f32_to_f16(float f) {
  uint32_t bits = 0;
  std::memcpy(&bits, &f, 4);
  const uint32_t sign = (bits >> 16) & 0x8000u;
  int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
  uint32_t mant = bits & 0x7FFFFFu;
  if (exp <= 0) {
    if (exp < -10) return static_cast<uint16_t>(sign);
    mant = (mant | 0x800000u) >> (1 - exp);
    return static_cast<uint16_t>(sign | ((mant + 0x1000u) >> 13));
  }
  if (exp >= 31) {
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>(sign | 0x7E00u);  // NaN
    return static_cast<uint16_t>(sign | 0x7C00u);  // Inf
  }
  const uint32_t round_bit = (mant & 0x1FFFu);
  mant >>= 13;
  if (round_bit > 0x1000u || (round_bit == 0x1000u && (mant & 1u))) {
    ++mant;
    if (mant == 0x400u) {
      mant = 0;
      ++exp;
      if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    }
  }
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | mant);
}

float f16_to_f32(uint16_t h) {
  const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
  const uint32_t exp = (h >> 10) & 0x1Fu;
  const uint32_t mant = h & 0x3FFu;
  uint32_t bits = 0;
  if (exp == 0) {
    if (mant == 0) {
      bits = sign;
    } else {
      float v = std::ldexp(static_cast<float>(mant), -24);
      return sign ? -v : v;
    }
  } else if (exp == 31) {
    bits = sign | 0x7F800000u | (mant << 13);
  } else {
    bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
  }
  float out = 0.0f;
  std::memcpy(&out, &bits, 4);
  return out;
}

}  // namespace

void fwht_32_host(float x[32]) {
  constexpr float kInvSqrt32 = 0.17677669529663689f;
  for (int step = 1; step < 32; step <<= 1) {
    for (int i = 0; i < 32; i += (step << 1)) {
      for (int j = 0; j < step; ++j) {
        const float a = x[i + j];
        const float b = x[i + j + step];
        x[i + j] = a + b;
        x[i + j + step] = a - b;
      }
    }
  }
  for (int i = 0; i < 32; ++i) x[i] *= kInvSqrt32;
}

void q4_had_pack_host(const float* src, int num_rows, int dim, uint8_t* dst_packed, uint16_t* dst_scales_fp16) {
  if (!src || !dst_packed || !dst_scales_fp16 || num_rows <= 0 || dim <= 0 || (dim % 32) != 0) return;
  const int groups = dim / 32;
  for (int r = 0; r < num_rows; ++r) {
    for (int g = 0; g < groups; ++g) {
      float buf[32];
      const float* row_ptr = src + static_cast<size_t>(r) * dim + static_cast<size_t>(g) * 32;
      for (int i = 0; i < 32; ++i) buf[i] = std::isfinite(row_ptr[i]) ? row_ptr[i] : 0.0f;
      fwht_32_host(buf);

      float amax = 0.0f;
      for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(buf[i]));
      const float scale = (amax > 1e-12f) ? std::min(amax / 7.0f, 65504.0f) : 1.0f;
      const uint16_t sc16 = f32_to_f16(scale);
      const float eff_scale = f16_to_f32(sc16);
      const float inv_s = (eff_scale > 1e-12f) ? (1.0f / eff_scale) : 0.0f;
      dst_scales_fp16[static_cast<size_t>(r) * groups + g] = sc16;

      uint8_t* out_p = dst_packed + static_cast<size_t>(r) * (dim / 2) + static_cast<size_t>(g) * 16;
      for (int i = 0; i < 16; ++i) {
        int q0 = static_cast<int>(std::lrintf(buf[2 * i] * inv_s));
        int q1 = static_cast<int>(std::lrintf(buf[2 * i + 1] * inv_s));
        q0 = std::max(-7, std::min(7, q0));
        q1 = std::max(-7, std::min(7, q1));
        out_p[i] = static_cast<uint8_t>(((q0 + 8) & 0xFu) | (((q1 + 8) & 0xFu) << 4));
      }
    }
  }
}

void q4_had_unpack_host(const uint8_t* src_packed, const uint16_t* src_scales_fp16, int num_rows, int dim,
                        float* dst) {
  if (!src_packed || !src_scales_fp16 || !dst || num_rows <= 0 || dim <= 0 || (dim % 32) != 0) return;
  const int groups = dim / 32;
  for (int r = 0; r < num_rows; ++r) {
    for (int g = 0; g < groups; ++g) {
      const float scale = f16_to_f32(src_scales_fp16[static_cast<size_t>(r) * groups + g]);
      const uint8_t* in_p = src_packed + static_cast<size_t>(r) * (dim / 2) + static_cast<size_t>(g) * 16;
      float buf[32];
      for (int i = 0; i < 16; ++i) {
        const int n0 = static_cast<int>(in_p[i] & 0xFu) - 8;
        const int n1 = static_cast<int>((in_p[i] >> 4) & 0xFu) - 8;
        buf[2 * i] = static_cast<float>(n0) * scale;
        buf[2 * i + 1] = static_cast<float>(n1) * scale;
      }
      fwht_32_host(buf);
      float* out_row = dst + static_cast<size_t>(r) * dim + static_cast<size_t>(g) * 32;
      std::memcpy(out_row, buf, sizeof(buf));
    }
  }
}

}  // namespace bf::kv
