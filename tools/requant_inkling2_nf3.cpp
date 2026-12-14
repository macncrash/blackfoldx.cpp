// Blackfold Inkling-2-Small 3-GPU Requantizer (BF_NF3_G32 + NVFP4 Edge Layers + BF16 Vision)
//
// Converts one Inkling-2 safetensors shard at a time:
//   - model.visual.* (BF16 Vision tower): copied 100% verbatim.
//   - model.llm.* non-expert tensors (embed, unembed, attn, norms, convs, routers, attn_res):
//     copied 100% verbatim.
//   - Non-model MTP drafter tensors (layers.0..4.*, markov_head.*, etc.): skipped by default
//     (--keep-mtp to retain).
//   - Expert layers in --keep-nvfp4 (default: 0,47):
//       * If source is NVFP4: copied 100% verbatim (zero loss).
//       * If source is MXFP8: converted to exact ModelOpt NVFP4 (block-16 E4M3 + E2M1).
//   - All other expert layers (default: 1..46):
//       * Converted from NVFP4 or MXFP8 -> BF_NF3_G32 (3.25 bpw):
//         - Sign-magnitude 8-level optimal codebook:
//           c = (sign ? 4 : 0) | mag_idx, mag = {0.095f, 0.320f, 0.600f, 1.000f}
//         - 4-iteration ALS optimal scale per 32-element group, quantized to F8_E4M3 with
//           per-expert F32 amax and F32 outer_scale_denominator = 448.0f
//         - Final code re-assignment against the exact BF16-rounded quantized scale
//         - Sequential 3-bit little-endian bit packing (32 weights -> 12 bytes, 16-byte aligned rows)
//
// Build:
//   clang++ -O3 -std=c++17 -pthread tools/requant_inkling2_nf3.cpp -o requant_inkling2_nf3

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

// --- FP formats ---
static float g_e2m1_lut[16];
static float g_e4m3_lut[256];
static float g_e8m0_lut[256];

// Sign-magnitude NF3 codebook: bit 2 = sign, bits 0..1 = magnitude index.
static constexpr float kNf3Mid[3] = {0.2075f, 0.460f, 0.800f};
static constexpr float kNf3Val[8] = {
    0.095f, 0.320f, 0.600f, 1.000f, -0.095f, -0.320f, -0.600f, -1.000f};

// E2M1 positive midpoints for fast nearest quantization: {0, 0.5, 1, 1.5, 2, 3, 4, 6}
static constexpr float kE2m1Pos[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
static constexpr float kE2m1Mid[7] = {0.25f, 0.75f, 1.25f, 1.75f, 2.5f, 3.5f, 5.0f};

void init_luts() {
  for (int i = 0; i < 8; ++i) {
    g_e2m1_lut[i] = kE2m1Pos[i];
    g_e2m1_lut[8 + i] = -kE2m1Pos[i];
  }
  for (int n = 0; n < 256; ++n) {
    const float s = (n & 128) ? -1.0f : 1.0f;
    const int e = (n >> 3) & 15;
    const int m = n & 7;
    if (e == 15 && m == 7) {
      g_e4m3_lut[n] = 0.0f;
    } else if (e == 0) {
      g_e4m3_lut[n] = s * static_cast<float>(m) * (1.0f / 512.0f);
    } else {
      g_e4m3_lut[n] = s * (1.0f + static_cast<float>(m) * 0.125f) * std::ldexp(1.0f, e - 7);
    }
    g_e8m0_lut[n] = (n == 0) ? std::ldexp(1.0f, -127) : std::ldexp(1.0f, n - 127);
  }
}

inline float round_bf16(float x) {
  uint32_t u = 0;
  std::memcpy(&u, &x, 4);
  const uint32_t lsb = (u >> 16) & 1u;
  u += 0x7FFFu + lsb;
  u &= 0xFFFF0000u;
  float out = 0.0f;
  std::memcpy(&out, &u, 4);
  return out;
}

inline uint8_t float_to_pos_e4m3(float v) {
  if (!(v > 0.0f)) return 0;
  if (v >= 448.0f) return 126;
  int lo = 0, hi = 126;
  while (lo < hi) {
    const int mid = (lo + hi) >> 1;
    if (g_e4m3_lut[mid] < v) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  if (lo > 0 && std::fabs(g_e4m3_lut[lo - 1] - v) < std::fabs(g_e4m3_lut[lo] - v)) {
    return static_cast<uint8_t>(lo - 1);
  }
  return static_cast<uint8_t>(lo);
}

inline uint8_t quant_nf3_code(float v) {
  const uint8_t sign = (v < 0.0f) ? 4u : 0u;
  const float av = std::fabs(v);
  const uint8_t m = (av >= kNf3Mid[1]) ? ((av >= kNf3Mid[2]) ? 3u : 2u)
                                       : ((av >= kNf3Mid[0]) ? 1u : 0u);
  return sign | m;
}

inline uint8_t quant_e2m1_code(float v) {
  const uint8_t sign = (v < 0.0f) ? 8u : 0u;
  const float av = std::fabs(v);
  uint8_t m = 0;
  if (av < kE2m1Mid[3]) {
    if (av < kE2m1Mid[1]) {
      m = (av < kE2m1Mid[0]) ? 0u : 1u;
    } else {
      m = (av < kE2m1Mid[2]) ? 2u : 3u;
    }
  } else {
    if (av < kE2m1Mid[5]) {
      m = (av < kE2m1Mid[4]) ? 4u : 5u;
    } else {
      m = (av < kE2m1Mid[6]) ? 6u : 7u;
    }
  }
  return sign | m;
}

// Pack 32 3-bit codes (c[0..31]) into 12 bytes (sequential little-endian 3-bit layout).
inline void pack32_nf3(const uint8_t c[32], uint8_t out[12]) {
  for (int q = 0; q < 4; ++q) {
    const uint8_t* p = c + q * 8;
    const uint32_t w = static_cast<uint32_t>(p[0]) |
                       (static_cast<uint32_t>(p[1]) << 3) |
                       (static_cast<uint32_t>(p[2]) << 6) |
                       (static_cast<uint32_t>(p[3]) << 9) |
                       (static_cast<uint32_t>(p[4]) << 12) |
                       (static_cast<uint32_t>(p[5]) << 15) |
                       (static_cast<uint32_t>(p[6]) << 18) |
                       (static_cast<uint32_t>(p[7]) << 21);
    out[q * 3 + 0] = static_cast<uint8_t>(w & 0xFFu);
    out[q * 3 + 1] = static_cast<uint8_t>((w >> 8) & 0xFFu);
    out[q * 3 + 2] = static_cast<uint8_t>((w >> 16) & 0xFFu);
  }
}

// --- Minimal Safetensors Header Parser ---
struct TensorInfo {
  std::string name;
  std::string dtype;
  std::vector<int64_t> shape;
  uint64_t start = 0;
  uint64_t end = 0;
};

struct JsonP {
  const std::string& s;
  size_t i = 0;
  void ws() {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\n' || s[i] == '\r' || s[i] == '\t')) ++i;
  }
  bool eat(char c) {
    ws();
    if (i < s.size() && s[i] == c) {
      ++i;
      return true;
    }
    return false;
  }
  bool str(std::string& out) {
    ws();
    if (i >= s.size() || s[i] != '"') return false;
    ++i;
    out.clear();
    while (i < s.size()) {
      char c = s[i++];
      if (c == '"') return true;
      if (c == '\\' && i < s.size()) {
        char e = s[i++];
        if (e == 'n') out.push_back('\n');
        else if (e == 'r') out.push_back('\r');
        else if (e == 't') out.push_back('\t');
        else out.push_back(e);
      } else {
        out.push_back(c);
      }
    }
    return false;
  }
  bool i64(int64_t& out) {
    ws();
    size_t st = i;
    if (i < s.size() && (s[i] == '-' || s[i] == '+')) ++i;
    while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
    if (i == st) return false;
    out = std::stoll(s.substr(st, i - st));
    return true;
  }
  bool skip() {
    ws();
    if (i >= s.size()) return false;
    char c = s[i];
    if (c == '"') {
      std::string d;
      return str(d);
    }
    if (c == '{') {
      ++i;
      if (eat('}')) return true;
      while (true) {
        std::string k;
        if (!str(k) || !eat(':') || !skip()) return false;
        if (eat(',')) continue;
        return eat('}');
      }
    }
    if (c == '[') {
      ++i;
      if (eat(']')) return true;
      while (true) {
        if (!skip()) return false;
        if (eat(',')) continue;
        return eat(']');
      }
    }
    while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']' && s[i] != ' ' &&
           s[i] != '\n' && s[i] != '\r' && s[i] != '\t') {
      ++i;
    }
    return true;
  }
};

bool parse_safetensors_header(const std::string& json, std::map<std::string, TensorInfo>& out,
                              std::string& err) {
  JsonP p{json, 0};
  if (!p.eat('{')) {
    err = "expected '{'";
    return false;
  }
  if (p.eat('}')) return true;
  while (true) {
    std::string k;
    if (!p.str(k) || !p.eat(':')) {
      err = "bad header key";
      return false;
    }
    if (k == "__metadata__") {
      if (!p.skip()) {
        err = "bad __metadata__";
        return false;
      }
    } else {
      if (!p.eat('{')) {
        err = "bad tensor entry";
        return false;
      }
      TensorInfo ti;
      ti.name = k;
      while (true) {
        std::string fk;
        if (!p.str(fk) || !p.eat(':')) {
          err = "bad field key";
          return false;
        }
        if (fk == "dtype") {
          if (!p.str(ti.dtype)) return false;
        } else if (fk == "shape") {
          if (!p.eat('[')) return false;
          if (!p.eat(']')) {
            while (true) {
              int64_t d = 0;
              if (!p.i64(d)) return false;
              ti.shape.push_back(d);
              if (p.eat(',')) continue;
              if (!p.eat(']')) return false;
              break;
            }
          }
        } else if (fk == "data_offsets") {
          int64_t a = 0, b = 0;
          if (!p.eat('[') || !p.i64(a) || !p.eat(',') || !p.i64(b) || !p.eat(']')) return false;
          ti.start = static_cast<uint64_t>(a);
          ti.end = static_cast<uint64_t>(b);
        } else {
          if (!p.skip()) return false;
        }
        if (p.eat(',')) continue;
        if (!p.eat('}')) return false;
        break;
      }
      out[k] = std::move(ti);
    }
    if (p.eat(',')) continue;
    return p.eat('}');
  }
}

struct OutTensor {
  std::string name;
  std::string dtype;
  std::vector<int64_t> shape;
  // Either owned bytes OR passthrough slice from input file.
  std::vector<uint8_t> owned;
  uint64_t src_file_off = 0;
  uint64_t nbytes = 0;
  bool is_passthrough = false;
};

bool read_exact(FILE* f, uint64_t off, void* dst, size_t n) {
  if (::fseeko(f, static_cast<off_t>(off), SEEK_SET) != 0) return false;
  size_t done = 0;
  auto* p = static_cast<uint8_t*>(dst);
  while (done < n) {
    const size_t got = std::fread(p + done, 1, n - done, f);
    if (got == 0) return false;
    done += got;
  }
  return true;
}

bool write_exact(FILE* f, const void* src, size_t n) {
  size_t done = 0;
  const auto* p = static_cast<const uint8_t*>(src);
  while (done < n) {
    const size_t put = std::fwrite(p + done, 1, n - done, f);
    if (put == 0) return false;
    done += put;
  }
  return true;
}

// Parse "model.llm.layers.<L>.mlp.experts.<w13|w2>_weight"
bool parse_expert_weight_name(const std::string& name, int& layer_out, std::string& kind_out) {
  const std::string pfx = "model.llm.layers.";
  if (name.rfind(pfx, 0) != 0) return false;
  const size_t dot = name.find('.', pfx.size());
  if (dot == std::string::npos) return false;
  layer_out = std::atoi(name.substr(pfx.size(), dot - pfx.size()).c_str());
  const std::string rest = name.substr(dot + 1);
  if (rest == "mlp.experts.w13_weight") {
    kind_out = "w13";
    return true;
  }
  if (rest == "mlp.experts.w2_weight") {
    kind_out = "w2";
    return true;
  }
  return false;
}

// Decode 1 expert [N, K] into FP32 buffer `dst`.
void decode_expert_fp32(const uint8_t* codes, const uint8_t* scales, bool is_mxfp8,
                        float nvfp4_outer, int64_t N, int64_t K, float* dst) {
  if (is_mxfp8) {
    const int64_t n_groups = K / 32;
    for (int64_t r = 0; r < N; ++r) {
      const uint8_t* cr = codes + r * K;
      const uint8_t* sr = scales + r * n_groups;
      float* dr = dst + r * K;
      for (int64_t g = 0; g < n_groups; ++g) {
        const float sc = g_e8m0_lut[sr[g]];
        const uint8_t* cg = cr + g * 32;
        float* dg = dr + g * 32;
        for (int j = 0; j < 32; ++j) dg[j] = g_e4m3_lut[cg[j]] * sc;
      }
    }
  } else {
    const int64_t n_groups = K / 16;
    const int64_t row_bytes = K / 2;
    for (int64_t r = 0; r < N; ++r) {
      const uint8_t* cr = codes + r * row_bytes;
      const uint8_t* sr = scales + r * n_groups;
      float* dr = dst + r * K;
      for (int64_t g = 0; g < n_groups; ++g) {
        const float sc = g_e4m3_lut[sr[g]] * nvfp4_outer;
        const uint8_t* cg = cr + g * 8;
        float* dg = dr + g * 16;
        for (int j = 0; j < 8; ++j) {
          const uint8_t b = cg[j];
          dg[2 * j + 0] = g_e2m1_lut[b & 15u] * sc;
          dg[2 * j + 1] = g_e2m1_lut[b >> 4] * sc;
        }
      }
    }
  }
}

struct QuantStats {
  double sig = 0.0;
  double err = 0.0;
};

// Quantize 1 expert [N, K] FP32 -> BF_NF3_G32 (group=32, 3-bit sign-magnitude + E4M3 scales).
QuantStats encode_expert_nf3_g32(const float* src, int64_t N, int64_t K,
                                 uint8_t* out_codes, uint8_t* out_scales, float& out_amax) {
  const int64_t n_groups_row = K / 32;
  const int64_t total_groups = N * n_groups_row;
  std::vector<float> grp_scales(static_cast<size_t>(total_groups));

  float max_s = 0.0f;
  for (int64_t g = 0; g < total_groups; ++g) {
    const float* gp = src + g * 32;
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) {
      const float a = std::fabs(gp[i]);
      if (a > amax) amax = a;
    }
    float s = amax * 0.90f;
    if (s < 1e-12f) {
      grp_scales[static_cast<size_t>(g)] = 0.0f;
      continue;
    }
    for (int it = 0; it < 4; ++it) {
      const float inv_s = 1.0f / s;
      float num = 0.0f, den = 0.0f;
      for (int i = 0; i < 32; ++i) {
        const uint8_t c = quant_nf3_code(gp[i] * inv_s);
        const float q = kNf3Val[c];
        num += gp[i] * q;
        den += q * q;
      }
      if (den > 1e-12f) s = std::max(num / den, 1e-12f);
    }
    grp_scales[static_cast<size_t>(g)] = s;
    if (s > max_s) max_s = s;
  }

  out_amax = (max_s > 0.0f) ? max_s : 1e-6f;
  // Match exact GPU outer_of(): bf(amax) / bf(448.0f)
  const float outer = round_bf16(out_amax) / round_bf16(448.0f);
  const float inv_outer = (outer > 0.0f) ? (1.0f / outer) : 0.0f;

  QuantStats st{};
  uint8_t c32[32];
  for (int64_t g = 0; g < total_groups; ++g) {
    const float* gp = src + g * 32;
    const uint8_t sb = float_to_pos_e4m3(grp_scales[static_cast<size_t>(g)] * inv_outer);
    out_scales[g] = sb;
    const float sq = g_e4m3_lut[sb] * outer;
    const float inv_sq = (sq > 0.0f) ? (1.0f / sq) : 0.0f;
    for (int i = 0; i < 32; ++i) {
      const uint8_t c = quant_nf3_code(gp[i] * inv_sq);
      c32[i] = c;
      const double a = gp[i];
      const double b = static_cast<double>(kNf3Val[c]) * static_cast<double>(sq);
      st.sig += a * a;
      st.err += (a - b) * (a - b);
    }
    pack32_nf3(c32, out_codes + g * 12);
  }
  return st;
}

// Quantize 1 expert [N, K] FP32 -> ModelOpt NVFP4 (group=16, E2M1 + E4M3 scales + F32 amax, den=2688).
QuantStats encode_expert_nvfp4(const float* src, int64_t N, int64_t K,
                               uint8_t* out_codes, uint8_t* out_scales, float& out_amax) {
  const int64_t n_groups_row = K / 16;
  const int64_t total_groups = N * n_groups_row;
  float expert_amax = 0.0f;
  for (int64_t i = 0; i < N * K; ++i) {
    const float a = std::fabs(src[i]);
    if (a > expert_amax) expert_amax = a;
  }
  out_amax = (expert_amax > 0.0f) ? expert_amax : 1e-6f;
  const float outer = round_bf16(out_amax) / round_bf16(2688.0f);
  const float inv_6_outer = (outer > 0.0f) ? (1.0f / (6.0f * outer)) : 0.0f;

  QuantStats st{};
  for (int64_t g = 0; g < total_groups; ++g) {
    const float* gp = src + g * 16;
    float gmax = 0.0f;
    for (int i = 0; i < 16; ++i) {
      const float a = std::fabs(gp[i]);
      if (a > gmax) gmax = a;
    }
    const uint8_t sb = float_to_pos_e4m3(gmax * inv_6_outer);
    out_scales[g] = sb;
    const float sq = g_e4m3_lut[sb] * outer;
    const float inv_sq = (sq > 0.0f) ? (1.0f / sq) : 0.0f;
    uint8_t* dst_c = out_codes + g * 8;
    for (int j = 0; j < 8; ++j) {
      const uint8_t c0 = quant_e2m1_code(gp[2 * j + 0] * inv_sq);
      const uint8_t c1 = quant_e2m1_code(gp[2 * j + 1] * inv_sq);
      dst_c[j] = static_cast<uint8_t>((c0 & 15u) | ((c1 & 15u) << 4));
      const double a0 = gp[2 * j + 0], b0 = static_cast<double>(g_e2m1_lut[c0]) * sq;
      const double a1 = gp[2 * j + 1], b1 = static_cast<double>(g_e2m1_lut[c1]) * sq;
      st.sig += a0 * a0 + a1 * a1;
      st.err += (a0 - b0) * (a0 - b0) + (a1 - b1) * (a1 - b1);
    }
  }
  return st;
}

}  // namespace

int main(int argc, char** argv) {
  init_luts();
  std::string in_path, out_path;
  std::set<int> keep_nvfp4 = {0, 47};
  bool keep_mtp = false;
  unsigned n_threads = std::max(1u, std::thread::hardware_concurrency());

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--in" && i + 1 < argc) in_path = argv[++i];
    else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
    else if (a == "--threads" && i + 1 < argc) n_threads = std::max(1, std::atoi(argv[++i]));
    else if (a == "--keep-mtp") keep_mtp = true;
    else if (a == "--keep-nvfp4" && i + 1 < argc) {
      keep_nvfp4.clear();
      std::stringstream ss(argv[++i]);
      std::string tok;
      while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) keep_nvfp4.insert(std::atoi(tok.c_str()));
      }
    }
  }
  if (in_path.empty() || out_path.empty()) {
    std::cerr << "usage: requant_inkling2_nf3 --in IN.safetensors --out OUT.safetensors "
                 "[--keep-nvfp4 0,47] [--keep-mtp] [--threads N]\n";
    return 2;
  }

  const auto t0 = std::chrono::steady_clock::now();
  FILE* fin = std::fopen(in_path.c_str(), "rb");
  if (!fin) {
    std::perror(in_path.c_str());
    return 1;
  }
  uint64_t hlen = 0;
  if (std::fread(&hlen, 8, 1, fin) != 1 || hlen == 0 || hlen > (64ull << 20)) {
    std::cerr << "invalid safetensors header length\n";
    std::fclose(fin);
    return 1;
  }
  std::string hjson(hlen, '\0');
  if (std::fread(&hjson[0], 1, hlen, fin) != hlen) {
    std::cerr << "failed reading header\n";
    std::fclose(fin);
    return 1;
  }
  const uint64_t data_base = 8ull + hlen;

  std::map<std::string, TensorInfo> tensors;
  std::string err;
  if (!parse_safetensors_header(hjson, tensors, err)) {
    std::cerr << "header parse error: " << err << "\n";
    std::fclose(fin);
    return 1;
  }

  // Identify expert groups in this shard that need conversion.
  std::set<std::string> consumed;
  std::vector<OutTensor> out_tensors;

  for (const auto& kv : tensors) {
    const std::string& name = kv.first;
    const TensorInfo& ti = kv.second;
    int layer_idx = -1;
    std::string kind;
    if (!parse_expert_weight_name(name, layer_idx, kind)) continue;

    const bool want_nvfp4 = (keep_nvfp4.count(layer_idx) > 0);
    const bool src_mxfp8 = (ti.dtype == "F8_E4M3");
    const bool src_nvfp4 = (ti.dtype == "U8");
    if (!src_mxfp8 && !src_nvfp4) {
      std::cerr << "unexpected expert dtype " << ti.dtype << " for " << name << "\n";
      std::fclose(fin);
      return 1;
    }

    // Case 1: Already NVFP4 and we want NVFP4 -> pass through verbatim!
    if (want_nvfp4 && src_nvfp4) {
      std::cerr << "  L" << layer_idx << " " << kind << ": NVFP4 -> NVFP4 (verbatim copy)\n";
      continue;
    }

    const std::string sc_name = name + "_scale";
    const std::string am_name = name + "_amax";
    const std::string dn_name = name + "_outer_scale_denominator";
    auto it_sc = tensors.find(sc_name);
    if (it_sc == tensors.end()) {
      std::cerr << "missing scale tensor " << sc_name << "\n";
      std::fclose(fin);
      return 1;
    }
    consumed.insert(name);
    consumed.insert(sc_name);
    if (tensors.count(am_name)) consumed.insert(am_name);
    if (tensors.count(dn_name)) consumed.insert(dn_name);

    const int64_t E = ti.shape[0];
    const int64_t N = ti.shape[1];
    const int64_t K = src_mxfp8 ? ti.shape[2] : (ti.shape[2] * 2);

    // Read source codes + scales (+ amax/den if NVFP4).
    const size_t src_c_bytes = static_cast<size_t>(ti.end - ti.start);
    const size_t src_s_bytes = static_cast<size_t>(it_sc->second.end - it_sc->second.start);
    std::vector<uint8_t> src_c(src_c_bytes);
    std::vector<uint8_t> src_s(src_s_bytes);
    if (!read_exact(fin, data_base + ti.start, src_c.data(), src_c_bytes) ||
        !read_exact(fin, data_base + it_sc->second.start, src_s.data(), src_s_bytes)) {
      std::cerr << "failed reading source expert tensors for " << name << "\n";
      std::fclose(fin);
      return 1;
    }
    std::vector<float> src_amax(static_cast<size_t>(E), 0.0f);
    float src_den = 1.0f;
    if (src_nvfp4) {
      const auto& tam = tensors.at(am_name);
      const auto& tdn = tensors.at(dn_name);
      if (!read_exact(fin, data_base + tam.start, src_amax.data(), static_cast<size_t>(E) * 4) ||
          !read_exact(fin, data_base + tdn.start, &src_den, 4)) {
        std::cerr << "failed reading source amax/den for " << name << "\n";
        std::fclose(fin);
        return 1;
      }
    }

    const int64_t out_c_cols = want_nvfp4 ? (K / 2) : ((K * 3) / 8);
    const int64_t out_s_cols = want_nvfp4 ? (K / 16) : (K / 32);
    const size_t exp_src_c_bytes = src_c_bytes / static_cast<size_t>(E);
    const size_t exp_src_s_bytes = src_s_bytes / static_cast<size_t>(E);
    const size_t exp_out_c_bytes = static_cast<size_t>(N * out_c_cols);
    const size_t exp_out_s_bytes = static_cast<size_t>(N * out_s_cols);

    std::vector<uint8_t> out_c(static_cast<size_t>(E) * exp_out_c_bytes);
    std::vector<uint8_t> out_s(static_cast<size_t>(E) * exp_out_s_bytes);
    std::vector<float> out_am(static_cast<size_t>(E), 0.0f);
    const float out_den = want_nvfp4 ? 2688.0f : 448.0f;

    std::atomic<int64_t> next_e{0};
    std::vector<QuantStats> th_stats(n_threads);
    std::vector<std::thread> pool;
    pool.reserve(n_threads);
    for (unsigned t = 0; t < n_threads; ++t) {
      pool.emplace_back([&, t]() {
        std::vector<float> fp32(static_cast<size_t>(N * K));
        QuantStats acc{};
        while (true) {
          const int64_t e = next_e.fetch_add(1, std::memory_order_relaxed);
          if (e >= E) break;
          const float nv_outer =
              src_nvfp4 ? (round_bf16(src_amax[static_cast<size_t>(e)]) / round_bf16(src_den))
                        : 0.0f;
          decode_expert_fp32(src_c.data() + static_cast<size_t>(e) * exp_src_c_bytes,
                             src_s.data() + static_cast<size_t>(e) * exp_src_s_bytes, src_mxfp8,
                             nv_outer, N, K, fp32.data());
          QuantStats s{};
          if (want_nvfp4) {
            s = encode_expert_nvfp4(fp32.data(), N, K,
                                    out_c.data() + static_cast<size_t>(e) * exp_out_c_bytes,
                                    out_s.data() + static_cast<size_t>(e) * exp_out_s_bytes,
                                    out_am[static_cast<size_t>(e)]);
          } else {
            s = encode_expert_nf3_g32(fp32.data(), N, K,
                                      out_c.data() + static_cast<size_t>(e) * exp_out_c_bytes,
                                      out_s.data() + static_cast<size_t>(e) * exp_out_s_bytes,
                                      out_am[static_cast<size_t>(e)]);
          }
          acc.sig += s.sig;
          acc.err += s.err;
        }
        th_stats[t] = acc;
      });
    }
    for (auto& th : pool) th.join();

    double tot_sig = 0.0, tot_err = 0.0;
    for (const auto& s : th_stats) {
      tot_sig += s.sig;
      tot_err += s.err;
    }
    const double sqnr = 10.0 * std::log10(tot_sig / (tot_err + 1e-30));
    std::fprintf(stderr, "  L%02d %-3s: %s -> %s  (%5.2f GiB -> %5.2f GiB, SQNR = %.2f dB)\n",
                 layer_idx, kind.c_str(), src_mxfp8 ? "MXFP8" : "NVFP4",
                 want_nvfp4 ? "NVFP4  " : "NF3_G32",
                 static_cast<double>(src_c_bytes + src_s_bytes) / (1024.0 * 1024.0 * 1024.0),
                 static_cast<double>(out_c.size() + out_s.size()) / (1024.0 * 1024.0 * 1024.0), sqnr);

    OutTensor tc;
    tc.name = name;
    tc.dtype = "U8";
    tc.shape = {E, N, out_c_cols};
    tc.nbytes = out_c.size();
    tc.owned = std::move(out_c);
    out_tensors.push_back(std::move(tc));

    OutTensor ts;
    ts.name = sc_name;
    ts.dtype = "F8_E4M3";
    ts.shape = {E, N, out_s_cols};
    ts.nbytes = out_s.size();
    ts.owned = std::move(out_s);
    out_tensors.push_back(std::move(ts));

    OutTensor tam;
    tam.name = am_name;
    tam.dtype = "F32";
    tam.shape = {E};
    tam.nbytes = out_am.size() * sizeof(float);
    tam.owned.resize(tam.nbytes);
    std::memcpy(tam.owned.data(), out_am.data(), tam.nbytes);
    out_tensors.push_back(std::move(tam));

    OutTensor tdn;
    tdn.name = dn_name;
    tdn.dtype = "F32";
    tdn.shape = {1};
    tdn.nbytes = sizeof(float);
    tdn.owned.resize(4);
    std::memcpy(tdn.owned.data(), &out_den, 4);
    out_tensors.push_back(std::move(tdn));
  }

  // Add remaining passthrough tensors (model.llm.*, model.visual.*, and optionally MTP).
  for (const auto& kv : tensors) {
    const std::string& name = kv.first;
    if (consumed.count(name)) continue;
    const bool is_llm = (name.rfind("model.llm.", 0) == 0);
    const bool is_vis = (name.rfind("model.visual.", 0) == 0);
    if (!is_llm && !is_vis && !keep_mtp) continue;

    const TensorInfo& ti = kv.second;
    OutTensor ot;
    ot.name = name;
    ot.dtype = ti.dtype;
    ot.shape = ti.shape;
    ot.src_file_off = data_base + ti.start;
    ot.nbytes = ti.end - ti.start;
    ot.is_passthrough = true;
    out_tensors.push_back(std::move(ot));
  }

  // Sort deterministically by name and compute aligned 64-byte offsets? Safetensors uses contiguous
  // offsets (no padding required, standard HF format).
  std::sort(out_tensors.begin(), out_tensors.end(),
            [](const OutTensor& a, const OutTensor& b) { return a.name < b.name; });

  // Build output JSON header.
  std::ostringstream oss;
  oss << "{\"__metadata__\":{\"format\":\"pt\",\"blackfold_quant\":\"nf3_g32_mixed\"}";
  uint64_t cur_off = 0;
  for (const auto& ot : out_tensors) {
    oss << ",\"" << ot.name << "\":{\"dtype\":\"" << ot.dtype << "\",\"shape\":[";
    for (size_t i = 0; i < ot.shape.size(); ++i) {
      if (i > 0) oss << ",";
      oss << ot.shape[i];
    }
    oss << "],\"data_offsets\":[" << cur_off << "," << (cur_off + ot.nbytes) << "]}";
    cur_off += ot.nbytes;
  }
  oss << "}";
  std::string out_json = oss.str();
  // Pad header with spaces so (8 + out_json.size()) is 64-byte aligned for optimal mmap alignment!
  while (((8u + out_json.size()) & 63u) != 0u) out_json.push_back(' ');

  FILE* fout = (out_path == "-") ? stdout : std::fopen(out_path.c_str(), "wb");
  if (!fout) {
    std::perror(out_path.c_str());
    std::fclose(fin);
    return 1;
  }
  const uint64_t out_hlen = static_cast<uint64_t>(out_json.size());
  if (!write_exact(fout, &out_hlen, 8) || !write_exact(fout, out_json.data(), out_json.size())) {
    std::cerr << "failed writing output header\n";
    std::fclose(fout);
    std::fclose(fin);
    return 1;
  }

  std::vector<uint8_t> copy_buf(16ull << 20);
  for (const auto& ot : out_tensors) {
    if (!ot.is_passthrough) {
      if (!write_exact(fout, ot.owned.data(), ot.owned.size())) {
        std::cerr << "failed writing tensor " << ot.name << "\n";
        std::fclose(fout);
        std::fclose(fin);
        return 1;
      }
    } else {
      uint64_t rem = ot.nbytes;
      uint64_t off = ot.src_file_off;
      while (rem > 0) {
        const size_t chunk = static_cast<size_t>(std::min<uint64_t>(rem, copy_buf.size()));
        if (!read_exact(fin, off, copy_buf.data(), chunk) ||
            !write_exact(fout, copy_buf.data(), chunk)) {
          std::cerr << "failed copying passthrough tensor " << ot.name << "\n";
          std::fclose(fout);
          std::fclose(fin);
          return 1;
        }
        off += chunk;
        rem -= chunk;
      }
    }
  }

  if (fout != stdout) {
    std::fclose(fout);
  } else {
    std::fflush(stdout);
  }
  std::fclose(fin);

  const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::fprintf(stderr, "DONE %s -> %s (%zu tensors, %.2f GiB in %.1fs)\n", in_path.c_str(),
               out_path.c_str(), out_tensors.size(),
               static_cast<double>(cur_off) / (1024.0 * 1024.0 * 1024.0), sec);
  return 0;
}
