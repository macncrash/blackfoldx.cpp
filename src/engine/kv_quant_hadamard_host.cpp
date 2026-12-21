#include "blackfold/kv_quant_hadamard.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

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

void q4_had_pack_strided_host(const float* src, int kv_heads, int num_tokens, int dim, int max_ctx, int pos0,
                              bool src_row_major, uint8_t* dst_packed, uint16_t* dst_scales_fp16) {
  if (!src || !dst_packed || !dst_scales_fp16 || kv_heads <= 0 || num_tokens <= 0 || dim <= 0 ||
      (dim % 32) != 0 || max_ctx <= 0 || pos0 < 0) {
    return;
  }
  const int groups = dim / 32;
  for (int h = 0; h < kv_heads; ++h) {
    for (int t = 0; t < num_tokens; ++t) {
      const size_t src_vec = src_row_major
                                 ? (static_cast<size_t>(t) * kv_heads + static_cast<size_t>(h))
                                 : (static_cast<size_t>(h) * num_tokens + static_cast<size_t>(t));
      const int dst_tok = (pos0 + t) % max_ctx;
      const size_t dst_row = static_cast<size_t>(h) * max_ctx + static_cast<size_t>(dst_tok);
      q4_had_pack_host(src + src_vec * static_cast<size_t>(dim), 1, dim,
                       dst_packed + dst_row * static_cast<size_t>(dim / 2),
                       dst_scales_fp16 + dst_row * static_cast<size_t>(groups));
    }
  }
}

void q4_had_inkling2_attend_host(const float* q_prep, const uint8_t* k_packed, const uint16_t* k_scales,
                                 const uint8_t* v_packed, const uint16_t* v_scales, const float* rel_table,
                                 const float* sink, const float* gate, const int32_t* rpos,
                                 const int32_t* rseg, const Inkling2SegPod* segs, float* out, int rows,
                                 int q_heads, int kv_heads, int head_dim, int ring, float attn_scale) {
  if (!q_prep || !k_packed || !k_scales || !v_packed || !v_scales || !rel_table || !sink || !gate ||
      !rpos || !rseg || !segs || !out || rows <= 0 || q_heads <= 0 || kv_heads <= 0 ||
      head_dim <= 0 || (head_dim % 32) != 0 || ring <= 0) {
    return;
  }
  constexpr int kRelExtent = 1024;
  const int groups = head_dim / 32;
  const int group_ratio = std::max(1, q_heads / kv_heads);
  std::vector<float> q_rot(static_cast<size_t>(head_dim));
  std::vector<float> acc(static_cast<size_t>(head_dim));

  for (int r = 0; r < rows; ++r) {
    const int pos = rpos[r];
    const Inkling2SegPod seg = segs[rseg[r]];
    const int64_t tok_off = seg.off / head_dim;
    for (int qh = 0; qh < q_heads; ++qh) {
      const int kvh = std::min(kv_heads - 1, qh / group_ratio);
      const size_t rh = static_cast<size_t>(r) * q_heads + static_cast<size_t>(qh);
      for (int g = 0; g < groups; ++g) {
        float buf[32];
        std::memcpy(buf, q_prep + rh * static_cast<size_t>(head_dim) + static_cast<size_t>(g) * 32,
                    sizeof(buf));
        fwht_32_host(buf);
        std::memcpy(q_rot.data() + static_cast<size_t>(g) * 32, buf, sizeof(buf));
      }
      std::fill(acc.begin(), acc.end(), 0.0f);
      float m_max = -std::numeric_limits<float>::infinity();
      float l_sum = 0.0f;

      for (int kp = 0; kp <= pos; ++kp) {
        const int64_t tok_idx = tok_off + static_cast<int64_t>(kp % ring);
        const size_t row_idx = static_cast<size_t>(kvh) * static_cast<size_t>(ring) +
                               static_cast<size_t>(tok_idx);
        const uint8_t* kp_row = k_packed + row_idx * static_cast<size_t>(head_dim / 2);
        const uint16_t* ks_row = k_scales + row_idx * static_cast<size_t>(groups);
        const uint8_t* vp_row = v_packed + row_idx * static_cast<size_t>(head_dim / 2);
        const uint16_t* vs_row = v_scales + row_idx * static_cast<size_t>(groups);

        float dot = 0.0f;
        for (int g = 0; g < groups; ++g) {
          const float ks = f16_to_f32(ks_row[g]);
          for (int i = 0; i < 16; ++i) {
            const uint8_t b = kp_row[g * 16 + i];
            const float k0 = static_cast<float>(static_cast<int>(b & 0xFu) - 8) * ks;
            const float k1 = static_cast<float>(static_cast<int>((b >> 4) & 0xFu) - 8) * ks;
            dot += q_rot[static_cast<size_t>(g) * 32 + 2 * i] * k0;
            dot += q_rot[static_cast<size_t>(g) * 32 + 2 * i + 1] * k1;
          }
        }
        const int d_rel = pos - kp;
        const float bias = (d_rel < kRelExtent) ? rel_table[rh * kRelExtent + static_cast<size_t>(d_rel)] : 0.0f;
        const float score = dot * attn_scale + bias;
        const float m_new = std::max(m_max, score);
        const float alpha = std::isinf(m_max) ? 0.0f : std::exp(m_max - m_new);
        const float beta = std::exp(score - m_new);
        l_sum = l_sum * alpha + beta;
        m_max = m_new;

        for (int g = 0; g < groups; ++g) {
          const float vs = f16_to_f32(vs_row[g]);
          for (int i = 0; i < 16; ++i) {
            const uint8_t b = vp_row[g * 16 + i];
            const float v0 = static_cast<float>(static_cast<int>(b & 0xFu) - 8) * vs;
            const float v1 = static_cast<float>(static_cast<int>((b >> 4) & 0xFu) - 8) * vs;
            acc[static_cast<size_t>(g) * 32 + 2 * i] =
                acc[static_cast<size_t>(g) * 32 + 2 * i] * alpha + beta * v0;
            acc[static_cast<size_t>(g) * 32 + 2 * i + 1] =
                acc[static_cast<size_t>(g) * 32 + 2 * i + 1] * alpha + beta * v1;
          }
        }
      }

      const float sk = sink[rh];
      const float mf = std::max(m_max, sk);
      const float a = std::isinf(m_max) ? 0.0f : std::exp(m_max - mf);
      const float denom = l_sum * a + std::exp(sk - mf);
      const float inv = (denom > 0.0f) ? (a / denom) : 0.0f;
      for (int g = 0; g < groups; ++g) {
        float buf[32];
        for (int i = 0; i < 32; ++i) buf[i] = acc[static_cast<size_t>(g) * 32 + i] * inv;
        fwht_32_host(buf);
        for (int i = 0; i < 32; ++i) {
          const size_t idx = rh * static_cast<size_t>(head_dim) + static_cast<size_t>(g) * 32 + i;
          const float gv = gate[idx];
          out[idx] = buf[i] * (1.0f / (1.0f + std::exp(-gv)));
        }
      }
    }
  }
}

}  // namespace bf::kv
