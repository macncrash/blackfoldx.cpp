// Blackfold Native Grid-Aware Abliteration Engine for DeepSeek-V4.1-Flash-1214
// Native formats (100% lossless, zero requantization):
//   - Routed MoE Experts: MXFP4 (I8-packed E2M1 + F8_E8M0 1x32 scales)
//   - Attention & Shared Experts: FP8 (F8_E4M3 + F8_E8M0 32x32 scales)
//   - Compressor, Indexer weights_proj, FFN Gate, head.weight: BF16
//
// Features:
//   - Exact 0.000000e+00 lossless round-trip --self-test on MXFP4, FP8 32x32, and BF16.
//   - Exact discrete residual-polish stepping on sorted 15-level E2M1 and 240-level E4M3 grids
//     while holding 100% of UE8M0 scales bit-identical.
//   - Control-Boundary Lexotomy on head.weight: preserves exact stock rows for id <= 2 and id >= 128000.
//   - Fail-closed multi-direction G-QUANT gate (sub_res <= 0.05, rel_frob <= 0.15).
//   - Preserves exact safetensors header key order, __metadata__, and atomic .tmp -> rename.
//
// Build:
//   g++ -O3 -ffp-contract=off -std=c++17 -pthread tools/abliterate_dsv41_native.cpp -o abliterate_dsv41_native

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
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

static float g_ue8m0_lut[256];
static float g_e4m3_raw[256];

// Sorted 15-level E2M1 grid
static constexpr float kE2m1SortedVal[15] = {
    -6.0f, -4.0f, -3.0f, -2.0f, -1.5f, -1.0f, -0.5f, 0.0f,
     0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f};
static constexpr uint8_t kE2m1NibToSorted[16] = {
    7, 8, 9, 10, 11, 12, 13, 14, 7, 6, 5, 4, 3, 2, 1, 0};
static constexpr uint8_t kE2m1SortedToNib[15] = {
    15, 14, 13, 12, 11, 10, 9, 0, 1, 2, 3, 4, 5, 6, 7};

// Sorted finite E4M3 grid (excluding NaN 0x7F/0xFF and canonicalizing -0.0 0x80 -> 0x00)
static std::vector<float> g_fp8_sorted_val;
static std::vector<uint8_t> g_fp8_sorted_code;
static uint8_t g_fp8_u8_to_sorted[256];

void init_luts() {
  for (int n = 0; n < 256; ++n) {
    if (n == 255) g_ue8m0_lut[n] = 0.0f;
    else if (n == 0) g_ue8m0_lut[n] = std::ldexp(1.0f, -127);
    else g_ue8m0_lut[n] = std::ldexp(1.0f, n - 127);

    const float s = (n & 128) ? -1.0f : 1.0f;
    const int e = (n >> 3) & 15;
    const int m = n & 7;
    if (e == 15 && m == 7) g_e4m3_raw[n] = NAN;
    else if (e == 0) g_e4m3_raw[n] = s * static_cast<float>(m) * (1.0f / 512.0f);
    else g_e4m3_raw[n] = s * (1.0f + static_cast<float>(m) * 0.125f) * std::ldexp(1.0f, e - 7);
  }
  std::vector<std::pair<float, uint8_t>> items;
  items.reserve(253);
  for (int n = 0; n < 256; ++n) {
    if (n == 0x7F || n == 0xFF || n == 0x80) continue;
    items.push_back({g_e4m3_raw[n], static_cast<uint8_t>(n)});
  }
  std::sort(items.begin(), items.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
  g_fp8_sorted_val.resize(items.size());
  g_fp8_sorted_code.resize(items.size());
  for (size_t i = 0; i < items.size(); ++i) {
    g_fp8_sorted_val[i] = items[i].first;
    g_fp8_sorted_code[i] = items[i].second;
    g_fp8_u8_to_sorted[items[i].second] = static_cast<uint8_t>(i);
  }
  g_fp8_u8_to_sorted[0x80] = g_fp8_u8_to_sorted[0x00];
  g_fp8_u8_to_sorted[0x7F] = g_fp8_u8_to_sorted[0x00];
  g_fp8_u8_to_sorted[0xFF] = g_fp8_u8_to_sorted[0x00];
}

inline uint8_t nearest_fp8_sorted_idx(float v) {
  const auto& sv = g_fp8_sorted_val;
  if (v <= sv.front()) return 0;
  if (v >= sv.back()) return static_cast<uint8_t>(sv.size() - 1);
  auto it = std::lower_bound(sv.begin(), sv.end(), v);
  size_t idx = static_cast<size_t>(it - sv.begin());
  if (idx > 0 && std::fabs(sv[idx - 1] - v) < std::fabs(sv[idx] - v)) --idx;
  return static_cast<uint8_t>(idx);
}

inline uint16_t float_to_bf16(float x) {
  uint32_t u = 0;
  std::memcpy(&u, &x, 4);
  const uint32_t lsb = (u >> 16) & 1u;
  u += 0x7FFFu + lsb;
  return static_cast<uint16_t>(u >> 16);
}

inline float bf16_to_float(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16u;
  float out = 0.0f;
  std::memcpy(&out, &u, 4);
  return out;
}

inline float fp16_to_float(uint16_t h) {
  uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  uint32_t exp = (h >> 10) & 0x1Fu;
  uint32_t mant = h & 0x03FFu;
  uint32_t u = 0;
  if (exp == 0) {
    if (mant == 0) u = sign;
    else {
      float f = std::ldexp(static_cast<float>(mant), -24);
      return sign ? -f : f;
    }
  } else if (exp == 31) {
    u = sign | 0x7F800000u | (mant << 13);
  } else {
    u = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float out = 0.0f;
  std::memcpy(&out, &u, 4);
  return out;
}

inline uint16_t float_to_fp16(float x) {
  uint32_t u = 0;
  std::memcpy(&u, &x, 4);
  uint32_t sign = (u >> 16) & 0x8000u;
  int32_t exp = static_cast<int32_t>((u >> 23) & 0xFFu) - 127;
  uint32_t mant = u & 0x007FFFFFu;
  if (exp == 128) return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
  if (exp > 15) return static_cast<uint16_t>(sign | 0x7BFFu);
  if (exp < -14) {
    if (exp < -24) return static_cast<uint16_t>(sign);
    mant |= 0x00800000u;
    int shift = -14 - exp;
    uint32_t sub = mant >> (shift + 13);
    uint32_t rem = mant & ((1u << (shift + 13)) - 1u);
    uint32_t half = 1u << (shift + 12);
    if (rem > half || (rem == half && (sub & 1u))) ++sub;
    return static_cast<uint16_t>(sign | sub);
  }
  uint32_t h_exp = static_cast<uint32_t>(exp + 15) << 10;
  uint32_t h_mant = mant >> 13;
  uint32_t rem = mant & 0x1FFFu;
  if (rem > 0x1000u || (rem == 0x1000u && (h_mant & 1u))) {
    ++h_mant;
    if (h_mant == 0x400u) {
      h_mant = 0;
      h_exp += 0x400u;
      if (h_exp >= 0x7C00u) return static_cast<uint16_t>(sign | 0x7BFFu);
    }
  }
  return static_cast<uint16_t>(sign | h_exp | h_mant);
}

// --- Safetensors Header Parser ---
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
  void ws() { while (i < s.size() && (s[i] == ' ' || s[i] == '\n' || s[i] == '\r' || s[i] == '\t')) ++i; }
  bool eat(char c) { ws(); if (i < s.size() && s[i] == c) { ++i; return true; } return false; }
  bool str(std::string& out) {
    ws(); if (i >= s.size() || s[i] != '"') return false;
    ++i; out.clear();
    while (i < s.size()) {
      char c = s[i++];
      if (c == '"') return true;
      if (c == '\\' && i < s.size()) {
        char e = s[i++];
        if (e == 'n') out.push_back('\n');
        else if (e == 'r') out.push_back('\r');
        else if (e == 't') out.push_back('\t');
        else out.push_back(e);
      } else out.push_back(c);
    }
    return false;
  }
  bool i64(int64_t& out) {
    ws(); size_t st = i;
    if (i < s.size() && (s[i] == '-' || s[i] == '+')) ++i;
    while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
    if (i == st) return false;
    out = std::stoll(s.substr(st, i - st));
    return true;
  }
  bool skip(std::string* raw_out = nullptr) {
    ws(); size_t st = i; if (i >= s.size()) return false;
    char c = s[i];
    if (c == '"') { std::string d; if (!str(d)) return false; if (raw_out) *raw_out = s.substr(st, i - st); return true; }
    if (c == '{') {
      ++i; if (eat('}')) { if (raw_out) *raw_out = s.substr(st, i - st); return true; }
      while (true) {
        std::string k; if (!str(k) || !eat(':') || !skip()) return false;
        if (eat(',')) continue;
        if (!eat('}')) return false;
        if (raw_out) *raw_out = s.substr(st, i - st);
        return true;
      }
    }
    if (c == '[') {
      ++i; if (eat(']')) { if (raw_out) *raw_out = s.substr(st, i - st); return true; }
      while (true) {
        if (!skip()) return false;
        if (eat(',')) continue;
        if (!eat(']')) return false;
        if (raw_out) *raw_out = s.substr(st, i - st);
        return true;
      }
    }
    while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']' && s[i] != ' ' &&
           s[i] != '\n' && s[i] != '\r' && s[i] != '\t') ++i;
    if (raw_out) *raw_out = s.substr(st, i - st);
    return true;
  }
};

bool parse_safetensors_header(const std::string& json, std::vector<std::string>& key_order,
                              std::map<std::string, TensorInfo>& out, std::string& metadata_raw,
                              std::string& err) {
  JsonP p{json, 0};
  if (!p.eat('{')) { err = "expected '{'"; return false; }
  if (p.eat('}')) return true;
  while (true) {
    std::string k;
    if (!p.str(k) || !p.eat(':')) { err = "bad header key"; return false; }
    if (k == "__metadata__") {
      if (!p.skip(&metadata_raw)) { err = "bad __metadata__"; return false; }
    } else {
      if (!p.eat('{')) { err = "bad tensor entry"; return false; }
      TensorInfo ti;
      ti.name = k;
      while (true) {
        std::string fk;
        if (!p.str(fk) || !p.eat(':')) { err = "bad field key"; return false; }
        if (fk == "dtype") { if (!p.str(ti.dtype)) return false; }
        else if (fk == "shape") {
          if (!p.eat('[')) return false;
          if (!p.eat(']')) {
            while (true) {
              int64_t d = 0; if (!p.i64(d)) return false;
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
      key_order.push_back(k);
      out[k] = std::move(ti);
    }
    if (p.eat(',')) continue;
    return p.eat('}');
  }
}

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

// --- Binary Plan Format ("DSAB0001") ---
struct DirSpec {
  float strength = 1.0f;
  std::vector<float> u;
};

struct AblationPlan {
  uint32_t d_model = 5120;
  uint32_t num_layers = 40;
  uint32_t lex_lo_max = 2;       // protect id <= 2 (BOS, EOS, PAD)
  uint32_t lex_hi_start = 128000;// protect id >= 128000 (all special/think/tool/MM tokens)
  float max_dir_res = 0.05f;
  float max_rel_frob = 0.15f;
  uint32_t base_passes = 2;
  uint32_t max_passes = 6;
  std::vector<std::vector<DirSpec>> layer_dirs;  // [num_layers]
  std::vector<DirSpec> head_dirs;
};

bool load_plan(const std::string& path, AblationPlan& plan, std::string& err) {
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) { err = "cannot open plan " + path; return false; }
  char magic[8]{};
  if (std::fread(magic, 1, 8, f) != 8 || std::memcmp(magic, "DSAB0001", 8) != 0) {
    std::fclose(f); err = "invalid plan magic"; return false;
  }
  auto rd_u32 = [&](uint32_t& v) { return std::fread(&v, 4, 1, f) == 1; };
  auto rd_f32 = [&](float& v) { return std::fread(&v, 4, 1, f) == 1; };
  if (!rd_u32(plan.d_model) || !rd_u32(plan.num_layers) || !rd_u32(plan.lex_lo_max) ||
      !rd_u32(plan.lex_hi_start) || !rd_f32(plan.max_dir_res) || !rd_f32(plan.max_rel_frob) ||
      !rd_u32(plan.base_passes) || !rd_u32(plan.max_passes)) {
    std::fclose(f); err = "truncated header"; return false;
  }
  auto rd_dirs = [&](std::vector<DirSpec>& dst) -> bool {
    uint32_t k = 0; if (!rd_u32(k)) return false;
    dst.resize(k);
    for (uint32_t i = 0; i < k; ++i) {
      if (!rd_f32(dst[i].strength)) return false;
      dst[i].u.resize(plan.d_model);
      if (std::fread(dst[i].u.data(), 4, plan.d_model, f) != plan.d_model) return false;
      double n2 = 0.0;
      for (float x : dst[i].u) n2 += static_cast<double>(x) * x;
      const float inv = (n2 > 1e-24) ? static_cast<float>(1.0 / std::sqrt(n2)) : 0.0f;
      for (float& x : dst[i].u) x *= inv;
    }
    return true;
  };
  plan.layer_dirs.resize(plan.num_layers);
  for (uint32_t l = 0; l < plan.num_layers; ++l) {
    if (!rd_dirs(plan.layer_dirs[l])) { std::fclose(f); err = "truncated layer dirs"; return false; }
  }
  if (!rd_dirs(plan.head_dirs)) { std::fclose(f); err = "truncated head dirs"; return false; }
  std::fclose(f);
  return true;
}

// --- Exact Residual-Polish Discrete Grid Stepper (1D vector length D) ---
struct Cand {
  float eff;
  float contrib;
  uint16_t pos;
  uint8_t next_idx;
};

struct StepScratch {
  std::vector<Cand> cands;
  std::vector<float> target_change;
};

void grid_step_1d(uint8_t* cur_idx, const float* w0, const float* scales, int D,
                  const float* grid_vals, int max_grid_idx,
                  const std::vector<DirSpec>& dirs, int n_passes, StepScratch& sc) {
  const size_t R = dirs.size();
  sc.target_change.resize(R);
  for (size_t r = 0; r < R; ++r) {
    double dot0 = 0.0;
    const float* du = dirs[r].u.data();
    for (int i = 0; i < D; ++i) dot0 += static_cast<double>(du[i]) * static_cast<double>(w0[i]);
    sc.target_change[r] = static_cast<float>(-static_cast<double>(dirs[r].strength) * dot0);
  }

  for (int pass = 0; pass < n_passes; ++pass) {
    bool any_moved = false;
    for (size_t r = 0; r < R; ++r) {
      const float* du = dirs[r].u.data();
      double cur_delta_dot = 0.0;
      for (int i = 0; i < D; ++i) {
        const float cw = grid_vals[cur_idx[i]] * scales[i];
        cur_delta_dot += static_cast<double>(du[i]) * static_cast<double>(cw - w0[i]);
      }
      const float rem = sc.target_change[r] - static_cast<float>(cur_delta_dot);
      const float need = std::fabs(rem);
      if (need < 1e-6f) continue;
      const float rem_sign = (rem >= 0.0f) ? 1.0f : -1.0f;

      sc.cands.clear();
      for (int i = 0; i < D; ++i) {
        const float d_val = du[i];
        const float s_val = scales[i];
        if (d_val == 0.0f || s_val <= 0.0f) continue;
        const int step = ((d_val * rem_sign) > 0.0f) ? 1 : -1;
        const int ci = static_cast<int>(cur_idx[i]);
        const int ni = ci + step;
        if (ni < 0 || ni > max_grid_idx) continue;
        const float dw = (grid_vals[ni] - grid_vals[ci]) * s_val;
        const float contrib = (d_val * dw) * rem_sign;
        const float cost = dw * dw;
        if (contrib > 1e-12f && cost > 1e-18f) {
          sc.cands.push_back(Cand{contrib / cost, contrib, static_cast<uint16_t>(i),
                                  static_cast<uint8_t>(ni)});
        }
      }
      if (sc.cands.empty()) continue;

      auto cmp_eff = [](const Cand& a, const Cand& b) { return a.eff > b.eff; };
      size_t limit = sc.cands.size();
      if (limit > 256) {
        std::nth_element(sc.cands.begin(), sc.cands.begin() + 256, sc.cands.end(), cmp_eff);
        double sum256 = 0.0;
        for (size_t k = 0; k < 256; ++k) sum256 += sc.cands[k].contrib;
        if (sum256 >= static_cast<double>(need)) limit = 256;
      }
      std::sort(sc.cands.begin(), sc.cands.begin() + limit, cmp_eff);

      double cs = 0.0;
      bool crossed = false;
      size_t cross_k = 0;
      for (size_t k = 0; k < limit; ++k) {
        const double prev = cs;
        cs += sc.cands[k].contrib;
        if (prev >= static_cast<double>(need)) break;
        if (cs >= static_cast<double>(need)) {
          crossed = true;
          cross_k = k;
          break;
        }
        cur_idx[sc.cands[k].pos] = sc.cands[k].next_idx;
        any_moved = true;
      }
      if (crossed) {
        const double rem_left = static_cast<double>(need) - (cs - sc.cands[cross_k].contrib);
        double best_err = rem_left;
        size_t best_idx = sc.cands.size();
        const double cross_err = std::fabs(sc.cands[cross_k].contrib - rem_left);
        if (cross_err < best_err) { best_err = cross_err; best_idx = cross_k; }
        for (size_t j = cross_k + 1; j < sc.cands.size(); ++j) {
          const double c = sc.cands[j].contrib;
          if (c < 2.0 * rem_left) {
            const double err = std::fabs(c - rem_left);
            if (err < best_err - 1e-12) { best_err = err; best_idx = j; }
          }
        }
        if (best_idx < sc.cands.size()) {
          cur_idx[sc.cands[best_idx].pos] = sc.cands[best_idx].next_idx;
          any_moved = true;
        }
      }
    }
    if (!any_moved) break;
  }
}

struct GQuantMetrics {
  double sub_res = 0.0;
  double rel_frob = 0.0;
  bool passed = true;
};

GQuantMetrics eval_g_quant(const float* w0, const float* w_req, int N, int K, int axis,
                           const std::vector<DirSpec>& dirs, float max_dir_res, float max_rel_frob) {
  const size_t R = dirs.size();
  double edit_sq = 0.0, res_sq = 0.0, diff_sq = 0.0, wedit_sq = 0.0;
  std::vector<double> c0(R), creq(R);

  if (axis == 1) {
    for (int row = 0; row < N; ++row) {
      const float* r0 = w0 + static_cast<size_t>(row) * K;
      const float* rq = w_req + static_cast<size_t>(row) * K;
      for (size_t j = 0; j < R; ++j) {
        const float* du = dirs[j].u.data();
        double d0 = 0.0, dq = 0.0;
        for (int k = 0; k < K; ++k) { d0 += static_cast<double>(r0[k]) * du[k]; dq += static_cast<double>(rq[k]) * du[k]; }
        c0[j] = d0; creq[j] = dq;
        const double l = dirs[j].strength;
        edit_sq += (l * d0) * (l * d0);
        res_sq += (dq - (1.0 - l) * d0) * (dq - (1.0 - l) * d0);
      }
      for (int k = 0; k < K; ++k) {
        double we = r0[k];
        for (size_t j = 0; j < R; ++j) we -= (dirs[j].strength * c0[j]) * dirs[j].u[k];
        const double d = rq[k] - we;
        diff_sq += d * d;
        wedit_sq += we * we;
      }
    }
  } else {
    for (int col = 0; col < K; ++col) {
      for (size_t j = 0; j < R; ++j) {
        const float* du = dirs[j].u.data();
        double d0 = 0.0, dq = 0.0;
        for (int row = 0; row < N; ++row) {
          const size_t idx = static_cast<size_t>(row) * K + col;
          d0 += static_cast<double>(du[row]) * w0[idx];
          dq += static_cast<double>(du[row]) * w_req[idx];
        }
        c0[j] = d0; creq[j] = dq;
        const double l = dirs[j].strength;
        edit_sq += (l * d0) * (l * d0);
        res_sq += (dq - (1.0 - l) * d0) * (dq - (1.0 - l) * d0);
      }
      for (int row = 0; row < N; ++row) {
        const size_t idx = static_cast<size_t>(row) * K + col;
        double we = w0[idx];
        for (size_t j = 0; j < R; ++j) we -= (dirs[j].strength * c0[j]) * dirs[j].u[row];
        const double d = w_req[idx] - we;
        diff_sq += d * d;
        wedit_sq += we * we;
      }
    }
  }

  GQuantMetrics m{};
  m.sub_res = std::sqrt(res_sq) / std::max(std::sqrt(edit_sq), 1e-12);
  m.rel_frob = std::sqrt(diff_sq) / std::max(std::sqrt(wedit_sq), 1e-12);
  m.passed = (m.sub_res <= max_dir_res && m.rel_frob <= max_rel_frob);
  return m;
}

// Classify DeepSeek-V4.1-Flash-1214 tensors:
// kind: 0 = BF16, 1 = FP8_32x32, 2 = MXFP4_1x32
bool classify_dsv41_tensor(const std::string& name, const TensorInfo& ti,
                           int& layer_out, int& axis_out, int& kind_out) {
  if (name == "head.weight") {
    layer_out = -1; axis_out = 1; kind_out = 0; return true;
  }
  const std::string pfx = "layers.";
  if (name.rfind(pfx, 0) != 0) return false;
  const size_t dot = name.find('.', pfx.size());
  if (dot == std::string::npos) return false;
  layer_out = std::atoi(name.substr(pfx.size(), dot - pfx.size()).c_str());
  const std::string rest = name.substr(dot + 1);

  if (rest == "attn.wo_b.weight" || rest == "ffn.shared_experts.w2.weight") {
    axis_out = 0; kind_out = (ti.dtype == "F8_E4M3") ? 1 : 0; return true;
  }
  if (rest == "attn.wq_a.weight" || rest == "attn.wkv.weight" ||
      rest == "ffn.shared_experts.w1.weight" || rest == "ffn.shared_experts.w3.weight") {
    axis_out = 1; kind_out = (ti.dtype == "F8_E4M3") ? 1 : 0; return true;
  }
  if (rest == "attn.compressor.wkv.weight" || rest == "attn.compressor.wgate.weight" ||
      rest == "attn.indexer.weights_proj.weight" || rest == "ffn.gate.weight") {
    axis_out = 1; kind_out = 0; return true;
  }
  if (rest.rfind("ffn.experts.", 0) == 0) {
    if (rest.size() > 10 && rest.compare(rest.size() - 10, 10, ".w2.weight") == 0) {
      axis_out = 0; kind_out = 2; return true;
    }
    if (rest.size() > 10 &&
        (rest.compare(rest.size() - 10, 10, ".w1.weight") == 0 ||
         rest.compare(rest.size() - 10, 10, ".w3.weight") == 0)) {
      axis_out = 1; kind_out = 2; return true;
    }
  }
  return false;
}

int run_self_test(const std::string& shard_path) {
  FILE* fin = std::fopen(shard_path.c_str(), "rb");
  if (!fin) { std::perror(shard_path.c_str()); return 1; }
  uint64_t hlen = 0;
  if (std::fread(&hlen, 8, 1, fin) != 1) { std::fclose(fin); return 1; }
  std::string hjson(hlen, '\0');
  if (std::fread(&hjson[0], 1, hlen, fin) != hlen) { std::fclose(fin); return 1; }
  const uint64_t base = 8ull + hlen;

  std::vector<std::string> order;
  std::map<std::string, TensorInfo> tensors;
  std::string meta_raw, err;
  if (!parse_safetensors_header(hjson, order, tensors, meta_raw, err)) {
    std::cerr << "self-test header error: " << err << "\n";
    std::fclose(fin); return 1;
  }

  double max_err_mxfp4 = 0.0, max_err_fp8 = 0.0, max_err_bf16 = 0.0;
  int n_mxfp4 = 0, n_fp8 = 0, n_bf16 = 0;
  uint64_t idx_diffs = 0;

  for (const auto& name : order) {
    const auto& ti = tensors[name];
    int l = 0, ax = 0, kind = 0;
    if (!classify_dsv41_tensor(name, ti, l, ax, kind)) continue;
    if (kind == 0 && n_bf16 < 3) {
      const size_t nb = static_cast<size_t>(ti.end - ti.start);
      std::vector<uint16_t> buf(nb / 2);
      if (!read_exact(fin, base + ti.start, buf.data(), nb)) return 1;
      for (uint16_t b : buf) {
        const float f = bf16_to_float(b);
        const uint16_t rt = float_to_bf16(f);
        if (rt != b) ++idx_diffs;
        max_err_bf16 = std::max<double>(max_err_bf16, std::fabs(f - bf16_to_float(rt)));
      }
      ++n_bf16;
    } else if (kind == 1 && n_fp8 < 4) {
      const std::string sc_name = name.substr(0, name.size() - 6) + "scale";
      if (!tensors.count(sc_name)) continue;
      const int64_t N = ti.shape[0], K = ti.shape[1];
      std::vector<uint8_t> w(static_cast<size_t>(N * K)), sc(static_cast<size_t>(tensors[sc_name].end - tensors[sc_name].start));
      if (!read_exact(fin, base + ti.start, w.data(), w.size())) return 1;
      if (!read_exact(fin, base + tensors[sc_name].start, sc.data(), sc.size())) return 1;
      const int64_t kb = (K + 31) / 32;
      for (int64_t r = 0; r < N; ++r) {
        for (int64_t c = 0; c < K; ++c) {
          const uint8_t b = w[r * K + c];
          const uint8_t sidx = g_fp8_u8_to_sorted[b];
          const uint8_t b_rt = g_fp8_sorted_code[sidx];
          const uint8_t sidx_rt = g_fp8_u8_to_sorted[b_rt];
          if (sidx_rt != sidx) ++idx_diffs;
          const float scale = g_ue8m0_lut[sc[(r / 32) * kb + (c / 32)]];
          const float v0 = g_fp8_sorted_val[sidx] * scale;
          const float v1 = g_fp8_sorted_val[sidx_rt] * scale;
          max_err_fp8 = std::max<double>(max_err_fp8, std::fabs(v0 - v1));
        }
      }
      ++n_fp8;
    } else if (kind == 2 && n_mxfp4 < 6) {
      const std::string sc_name = name.substr(0, name.size() - 6) + "scale";
      if (!tensors.count(sc_name)) continue;
      const int64_t N = ti.shape[0], K = ti.shape[1] * 2;
      const int64_t ng = K / 32;
      std::vector<uint8_t> w(static_cast<size_t>(N * ti.shape[1])), sc(static_cast<size_t>(N * ng));
      if (!read_exact(fin, base + ti.start, w.data(), w.size())) return 1;
      if (!read_exact(fin, base + tensors[sc_name].start, sc.data(), sc.size())) return 1;
      for (int64_t g = 0; g < N * ng; ++g) {
        const float scale = g_ue8m0_lut[sc[g]];
        for (int j = 0; j < 16; ++j) {
          const uint8_t b = w[g * 16 + j];
          const uint8_t s0 = kE2m1NibToSorted[b & 15u];
          const uint8_t s1 = kE2m1NibToSorted[b >> 4];
          const uint8_t nb = static_cast<uint8_t>(kE2m1SortedToNib[s0] | (kE2m1SortedToNib[s1] << 4));
          const uint8_t s0_rt = kE2m1NibToSorted[nb & 15u];
          const uint8_t s1_rt = kE2m1NibToSorted[nb >> 4];
          if (s0_rt != s0 || s1_rt != s1) ++idx_diffs;
          const float v0 = kE2m1SortedVal[s0] * scale, v0r = kE2m1SortedVal[s0_rt] * scale;
          const float v1 = kE2m1SortedVal[s1] * scale, v1r = kE2m1SortedVal[s1_rt] * scale;
          max_err_mxfp4 = std::max<double>(max_err_mxfp4, std::max(std::fabs(v0 - v0r), std::fabs(v1 - v1r)));
        }
      }
      ++n_mxfp4;
    }
  }
  std::fclose(fin);
  std::cout << "[self-test] " << shard_path
            << " | mxfp4=" << n_mxfp4 << " err=" << std::scientific << max_err_mxfp4
            << " | fp8_32x32=" << n_fp8 << " err=" << max_err_fp8
            << " | bf16=" << n_bf16 << " err=" << max_err_bf16
            << " | idx_diffs=" << idx_diffs << "\n";
  if (max_err_mxfp4 != 0.0 || max_err_fp8 != 0.0 || max_err_bf16 != 0.0 || idx_diffs != 0) {
    std::cerr << "[self-test] FAILED!\n";
    return 1;
  }
  std::cout << "[self-test] PASS (exact 0.000e+00 lossless round-trip)\n";
  return 0;
}

// --- TFDSMX01 In-Place Rank Cache Abliteration + Sparse Undo Patch ---
struct RankEntry {
  std::string key;
  std::string dtype;
  std::vector<int64_t> shape;
  uint64_t offset = 0;
  uint64_t bytes = 0;
};

bool parse_tfdsmx_index(const std::string& json, std::vector<RankEntry>& out,
                        std::map<std::string, size_t>& by_key, std::string& err) {
  JsonP p{json, 0};
  if (!p.eat('[')) { err = "index not array"; return false; }
  if (p.eat(']')) return true;
  while (true) {
    if (!p.eat('[')) { err = "bad row"; return false; }
    RankEntry e;
    if (!p.str(e.key) || !p.eat(',') || !p.str(e.dtype) || !p.eat(',') || !p.eat('[')) {
      err = "bad row header"; return false;
    }
    if (!p.eat(']')) {
      while (true) {
        int64_t d = 0;
        if (!p.i64(d)) { err = "bad shape dim"; return false; }
        e.shape.push_back(d);
        if (p.eat(',')) continue;
        if (!p.eat(']')) { err = "unterminated shape"; return false; }
        break;
      }
    }
    int64_t off = 0, nb = 0;
    if (!p.eat(',') || !p.i64(off) || !p.eat(',') || !p.i64(nb) || !p.eat(']')) {
      err = "bad off/bytes"; return false;
    }
    e.offset = static_cast<uint64_t>(off);
    e.bytes = static_cast<uint64_t>(nb);
    by_key[e.key] = out.size();
    out.push_back(std::move(e));
    if (p.eat(',')) continue;
    if (!p.eat(']')) { err = "unterminated index"; return false; }
    return true;
  }
}

// Returns true if tensor in TFDSMX01 should be edited.
// kind: 0=BF16, 1=FP8_32x32, 2=MXFP4_PACKED_3D, 3=F32_FROM_BF16, 4=F16_GATE
bool classify_rank_cache_entry(const RankEntry& e, int& layer_out, int& axis_out, int& kind_out) {
  if (e.key == "head.weight") {
    layer_out = -1; axis_out = 1; kind_out = 0; return true;
  }
  const std::string pfx = "layers.";
  if (e.key.rfind(pfx, 0) != 0) return false;
  const size_t dot = e.key.find('.', pfx.size());
  if (dot == std::string::npos) return false;
  layer_out = std::atoi(e.key.substr(pfx.size(), dot - pfx.size()).c_str());
  const std::string rest = e.key.substr(dot + 1);

  if (rest == "attn.wo_b.weight" || rest == "ffn.shared_experts.w2.weight") {
    axis_out = 0; kind_out = 1; return true;
  }
  if (rest == "attn.wq_a.weight" || rest == "attn.wkv.weight" ||
      rest == "ffn.shared_experts.w1.weight" || rest == "ffn.shared_experts.w3.weight") {
    axis_out = 1; kind_out = 1; return true;
  }
  if (rest == "attn.compressor.wkv.weight" || rest == "attn.compressor.wgate.weight") {
    axis_out = 1; kind_out = 0; return true;
  }
  if (rest == "attn.indexer.weights_proj.weight") {
    axis_out = 1; kind_out = 3; return true;
  }
  if (rest == "ffn.gate.weight") {
    axis_out = 1; kind_out = 4; return true;
  }
  if (rest == "ffn.experts.w2.weight") {
    axis_out = 0; kind_out = 2; return true;
  }
  if (rest == "ffn.experts.w1.weight" || rest == "ffn.experts.w3.weight") {
    axis_out = 1; kind_out = 2; return true;
  }
  return false;
}

bool write_undo_record(FILE* fundo, uint64_t file_off, const uint8_t* orig, const uint8_t* edited,
                       size_t len) {
  if (!fundo) return true;
  std::vector<std::pair<uint32_t, uint8_t>> diffs;
  diffs.reserve(len / 32);
  for (size_t i = 0; i < len; ++i) {
    if (orig[i] != edited[i]) diffs.emplace_back(static_cast<uint32_t>(i), orig[i]);
  }
  if (diffs.empty()) return true;
  if (diffs.size() * 5 < len) {
    uint8_t mode = 0;
    uint32_t cnt = static_cast<uint32_t>(diffs.size());
    if (!write_exact(fundo, &mode, 1) || !write_exact(fundo, &file_off, 8) ||
        !write_exact(fundo, &cnt, 4))
      return false;
    std::vector<uint8_t> packed(static_cast<size_t>(cnt) * 5);
    for (size_t i = 0; i < diffs.size(); ++i) {
      std::memcpy(packed.data() + i * 5, &diffs[i].first, 4);
      packed[i * 5 + 4] = diffs[i].second;
    }
    return write_exact(fundo, packed.data(), packed.size());
  } else {
    uint8_t mode = 1;
    uint32_t cnt = static_cast<uint32_t>(len);
    if (!write_exact(fundo, &mode, 1) || !write_exact(fundo, &file_off, 8) ||
        !write_exact(fundo, &cnt, 4))
      return false;
    return write_exact(fundo, orig, len);
  }
}

int run_restore_undo(const std::string& cache_path, const std::string& undo_path) {
  const auto t0 = std::chrono::steady_clock::now();
  FILE* fc = std::fopen(cache_path.c_str(), "r+b");
  if (!fc) { std::perror(cache_path.c_str()); return 1; }
  FILE* fu = std::fopen(undo_path.c_str(), "rb");
  if (!fu) { std::perror(undo_path.c_str()); std::fclose(fc); return 1; }
  char magic[8]{};
  if (std::fread(magic, 1, 8, fu) != 8 || std::memcmp(magic, "DSUN0001", 8) != 0) {
    std::cerr << "bad undo magic\n"; std::fclose(fc); std::fclose(fu); return 1;
  }
  uint64_t recs = 0, bytes_restored = 0;
  std::vector<uint8_t> buf;
  while (true) {
    uint8_t mode = 0;
    if (std::fread(&mode, 1, 1, fu) != 1) break;
    uint64_t foff = 0;
    uint32_t cnt = 0;
    if (std::fread(&foff, 8, 1, fu) != 1 || std::fread(&cnt, 4, 1, fu) != 1) {
      std::cerr << "truncated undo record\n"; return 1;
    }
    if (mode == 0) {
      buf.resize(static_cast<size_t>(cnt) * 5);
      if (std::fread(buf.data(), 1, buf.size(), fu) != buf.size()) return 1;
      // Find span [min_off, max_off] for a single fast read-modify-write per tensor!
      uint32_t lo = 0xFFFFFFFFu, hi = 0;
      for (uint32_t i = 0; i < cnt; ++i) {
        uint32_t r = 0;
        std::memcpy(&r, buf.data() + static_cast<size_t>(i) * 5, 4);
        lo = std::min(lo, r);
        hi = std::max(hi, r);
      }
      const size_t span = static_cast<size_t>(hi - lo) + 1;
      std::vector<uint8_t> block(span);
      if (!read_exact(fc, foff + lo, block.data(), span)) return 1;
      for (uint32_t i = 0; i < cnt; ++i) {
        uint32_t r = 0;
        std::memcpy(&r, buf.data() + static_cast<size_t>(i) * 5, 4);
        block[r - lo] = buf[static_cast<size_t>(i) * 5 + 4];
      }
      if (::fseeko(fc, static_cast<off_t>(foff + lo), SEEK_SET) != 0 ||
          !write_exact(fc, block.data(), span))
        return 1;
      bytes_restored += cnt;
    } else if (mode == 1) {
      buf.resize(cnt);
      if (std::fread(buf.data(), 1, cnt, fu) != cnt) return 1;
      if (::fseeko(fc, static_cast<off_t>(foff), SEEK_SET) != 0 || !write_exact(fc, buf.data(), cnt))
        return 1;
      bytes_restored += cnt;
    } else {
      std::cerr << "unknown undo mode\n"; return 1;
    }
    ++recs;
  }
  std::fclose(fu);
  std::fclose(fc);
  const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::cout << "[restore-undo] OK " << cache_path << " (" << recs << " tensors, "
            << (bytes_restored / (1024.0 * 1024.0)) << " MiB restored in " << std::fixed
            << std::setprecision(1) << dt << "s)\n";
  return 0;
}

int run_rank_cache_ablate(const std::string& cache_path, const std::string& plan_path,
                          const std::string& undo_path, uint32_t rank, uint32_t world,
                          unsigned n_threads) {
  AblationPlan plan;
  std::string err;
  if (!load_plan(plan_path, plan, err)) { std::cerr << err << "\n"; return 1; }

  const auto t0 = std::chrono::steady_clock::now();
  FILE* fc = std::fopen(cache_path.c_str(), "r+b");
  if (!fc) { std::perror(cache_path.c_str()); return 1; }
  if (::fseeko(fc, 0, SEEK_END) != 0) { std::fclose(fc); return 1; }
  const uint64_t flen = static_cast<uint64_t>(::ftello(fc));
  uint8_t tail[16];
  if (flen < 16 || !read_exact(fc, flen - 16, tail, 16) ||
      std::memcmp(tail + 8, "TFDSMX01", 8) != 0) {
    std::cerr << "not a TFDSMX01 rank cache: " << cache_path << "\n";
    std::fclose(fc); return 1;
  }
  uint64_t idx_off = 0;
  std::memcpy(&idx_off, tail, 8);
  std::string idx_json(static_cast<size_t>((flen - 16) - idx_off), '\0');
  if (!read_exact(fc, idx_off, idx_json.data(), idx_json.size())) { std::fclose(fc); return 1; }

  std::vector<RankEntry> entries;
  std::map<std::string, size_t> by_key;
  if (!parse_tfdsmx_index(idx_json, entries, by_key, err)) {
    std::cerr << "index parse error: " << err << "\n"; std::fclose(fc); return 1;
  }

  FILE* fundo = nullptr;
  const std::string undo_tmp = undo_path.empty() ? "" : (undo_path + ".tmp");
  if (!undo_path.empty()) {
    fundo = std::fopen(undo_tmp.c_str(), "wb");
    if (!fundo) { std::perror(undo_tmp.c_str()); std::fclose(fc); return 1; }
    if (!write_exact(fundo, "DSUN0001", 8)) { std::fclose(fundo); std::fclose(fc); return 1; }
  }

  uint64_t gq_fails = 0, total_codes = 0, changed_codes = 0;
  double worst_sub = 0.0, worst_frob = 0.0;
  size_t edited_entries = 0;

  for (const auto& e : entries) {
    int l = -1, axis = -1, kind = -1;
    if (!classify_rank_cache_entry(e, l, axis, kind)) continue;
    const std::vector<DirSpec>* dp =
        (l < 0) ? &plan.head_dirs
                : (static_cast<uint32_t>(l) < plan.num_layers ? &plan.layer_dirs[l] : nullptr);
    if (!dp || dp->empty()) continue;
    const auto& dirs = *dp;

    std::vector<uint8_t> orig(e.bytes);
    if (!read_exact(fc, e.offset, orig.data(), orig.size())) {
      std::cerr << "read failed: " << e.key << "\n"; return 1;
    }
    std::vector<uint8_t> data = orig;

    if (kind == 0 || kind == 3 || kind == 4) {
      const int64_t M = e.shape[0], K = e.shape[1];
      const bool is_head = (l < 0);
      const uint64_t vocab_lo = is_head ? (static_cast<uint64_t>(rank) * static_cast<uint64_t>(M)) : 0;
      std::vector<double> dots(dirs.size());
      for (int64_t r = 0; r < M; ++r) {
        if (is_head) {
          const uint64_t gid = vocab_lo + static_cast<uint64_t>(r);
          if (gid <= plan.lex_lo_max || gid >= plan.lex_hi_start) continue;
        }
        for (size_t j = 0; j < dirs.size(); ++j) {
          double d = 0.0;
          const float* u = dirs[j].u.data();
          if (kind == 0) {
            const auto* rowp = reinterpret_cast<const uint16_t*>(data.data()) + static_cast<size_t>(r) * K;
            for (int64_t k = 0; k < K; ++k) d += static_cast<double>(bf16_to_float(rowp[k])) * u[k];
          } else if (kind == 3) {
            const auto* rowp = reinterpret_cast<const float*>(data.data()) + static_cast<size_t>(r) * K;
            for (int64_t k = 0; k < K; ++k) d += static_cast<double>(rowp[k]) * u[k];
          } else {
            const auto* rowp = reinterpret_cast<const uint16_t*>(data.data()) + static_cast<size_t>(r) * K;
            for (int64_t k = 0; k < K; ++k) d += static_cast<double>(fp16_to_float(rowp[k])) * u[k];
          }
          dots[j] = d * dirs[j].strength;
        }
        if (kind == 0) {
          auto* rowp = reinterpret_cast<uint16_t*>(data.data()) + static_cast<size_t>(r) * K;
          for (int64_t k = 0; k < K; ++k) {
            double v = bf16_to_float(rowp[k]);
            for (size_t j = 0; j < dirs.size(); ++j) v -= dots[j] * dirs[j].u[k];
            rowp[k] = float_to_bf16(static_cast<float>(v));
          }
        } else if (kind == 3) {
          auto* rowp = reinterpret_cast<float*>(data.data()) + static_cast<size_t>(r) * K;
          for (int64_t k = 0; k < K; ++k) {
            double v = rowp[k];
            for (size_t j = 0; j < dirs.size(); ++j) v -= dots[j] * dirs[j].u[k];
            rowp[k] = bf16_to_float(float_to_bf16(static_cast<float>(v)));
          }
        } else {
          auto* rowp = reinterpret_cast<uint16_t*>(data.data()) + static_cast<size_t>(r) * K;
          for (int64_t k = 0; k < K; ++k) {
            double v = fp16_to_float(rowp[k]);
            for (size_t j = 0; j < dirs.size(); ++j) v -= dots[j] * dirs[j].u[k];
            rowp[k] = float_to_fp16(static_cast<float>(v));
          }
        }
      }
    } else if (kind == 1) {
      // Single FP8 32x32 matrix
      const std::string sc_key = e.key.substr(0, e.key.size() - 6) + "scale";
      const auto& se = entries[by_key.at(sc_key)];
      std::vector<uint8_t> sc(se.bytes);
      if (!read_exact(fc, se.offset, sc.data(), sc.size())) return 1;
      const int64_t N = e.shape[0], K = e.shape[1], kb = (K + 31) / 32;
      const float* grid_vals = g_fp8_sorted_val.data();
      const int max_grid = static_cast<int>(g_fp8_sorted_val.size() - 1);
      std::vector<uint8_t> idx0(static_cast<size_t>(N * K));
      std::vector<float> sc_full(static_cast<size_t>(N * K)), w0(static_cast<size_t>(N * K));
      for (int64_t r = 0; r < N; ++r) {
        for (int64_t c = 0; c < K; ++c) {
          const size_t p = static_cast<size_t>(r * K + c);
          const uint8_t sidx = g_fp8_u8_to_sorted[data[p]];
          const float sv = g_ue8m0_lut[sc[(r / 32) * kb + (c / 32)]];
          idx0[p] = sidx; sc_full[p] = sv; w0[p] = grid_vals[sidx] * sv;
        }
      }
      std::vector<uint8_t> idx_init = idx0;
      std::vector<double> dots(dirs.size());
      if (axis == 1) {
        for (int64_t r = 0; r < N; ++r) {
          for (size_t j = 0; j < dirs.size(); ++j) {
            double d = 0.0;
            for (int64_t c = 0; c < K; ++c) d += static_cast<double>(w0[r * K + c]) * dirs[j].u[c];
            dots[j] = d * dirs[j].strength;
          }
          for (int64_t c = 0; c < K; ++c) {
            const size_t p = static_cast<size_t>(r * K + c);
            double we = w0[p];
            for (size_t j = 0; j < dirs.size(); ++j) we -= dots[j] * dirs[j].u[c];
            idx_init[p] = (sc_full[p] > 0.0f) ? nearest_fp8_sorted_idx(static_cast<float>(we / sc_full[p])) : idx0[p];
          }
        }
      } else {
        for (int64_t c = 0; c < K; ++c) {
          for (size_t j = 0; j < dirs.size(); ++j) {
            double d = 0.0;
            for (int64_t r = 0; r < N; ++r) d += static_cast<double>(w0[r * K + c]) * dirs[j].u[r];
            dots[j] = d * dirs[j].strength;
          }
          for (int64_t r = 0; r < N; ++r) {
            const size_t p = static_cast<size_t>(r * K + c);
            double we = w0[p];
            for (size_t j = 0; j < dirs.size(); ++j) we -= dots[j] * dirs[j].u[r];
            idx_init[p] = (sc_full[p] > 0.0f) ? nearest_fp8_sorted_idx(static_cast<float>(we / sc_full[p])) : idx0[p];
          }
        }
      }
      StepScratch ssc;
      ssc.cands.reserve(plan.d_model);
      std::vector<uint8_t> idx_cur;
      std::vector<float> w_req(static_cast<size_t>(N * K)), col_w0(axis == 0 ? N : 0), col_sc(axis == 0 ? N : 0);
      std::vector<uint8_t> col_idx(axis == 0 ? N : 0);
      GQuantMetrics gm{};
      uint32_t passes = plan.base_passes;
      while (true) {
        idx_cur = idx_init;
        if (axis == 1) {
          for (int64_t r = 0; r < N; ++r)
            grid_step_1d(idx_cur.data() + r * K, w0.data() + r * K, sc_full.data() + r * K,
                         static_cast<int>(K), grid_vals, max_grid, dirs, static_cast<int>(passes), ssc);
        } else {
          for (int64_t c = 0; c < K; ++c) {
            for (int64_t r = 0; r < N; ++r) {
              const size_t p = static_cast<size_t>(r * K + c);
              col_idx[r] = idx_cur[p]; col_w0[r] = w0[p]; col_sc[r] = sc_full[p];
            }
            grid_step_1d(col_idx.data(), col_w0.data(), col_sc.data(), static_cast<int>(N),
                         grid_vals, max_grid, dirs, static_cast<int>(passes), ssc);
            for (int64_t r = 0; r < N; ++r) idx_cur[static_cast<size_t>(r * K + c)] = col_idx[r];
          }
        }
        for (size_t p = 0; p < idx_cur.size(); ++p) w_req[p] = grid_vals[idx_cur[p]] * sc_full[p];
        gm = eval_g_quant(w0.data(), w_req.data(), static_cast<int>(N), static_cast<int>(K), axis,
                          dirs, plan.max_dir_res, plan.max_rel_frob);
        if (gm.passed || passes >= plan.max_passes) break;
        passes = std::min(plan.max_passes, passes + 2u);
      }
      worst_sub = std::max(worst_sub, gm.sub_res);
      worst_frob = std::max(worst_frob, gm.rel_frob);
      if (!gm.passed) ++gq_fails;
      for (size_t p = 0; p < idx_cur.size(); ++p) {
        if (idx_cur[p] != idx0[p]) ++changed_codes;
        data[p] = g_fp8_sorted_code[idx_cur[p]];
      }
      total_codes += idx_cur.size();
    } else if (kind == 2) {
      // Packed 3D MXFP4 [E, N, K/2] + scale [E, N, K/32] — parallelize across E experts!
      const std::string sc_key = e.key.substr(0, e.key.size() - 6) + "scale";
      const auto& se = entries[by_key.at(sc_key)];
      std::vector<uint8_t> sc_all(se.bytes);
      if (!read_exact(fc, se.offset, sc_all.data(), sc_all.size())) return 1;
      const int64_t E = e.shape[0], N = e.shape[1], K_half = e.shape[2], K = K_half * 2;
      const int64_t ng = K / 32;
      const size_t exp_w_bytes = static_cast<size_t>(N * K_half);
      const size_t exp_s_bytes = static_cast<size_t>(N * ng);

      std::atomic<int64_t> next_e{0};
      std::mutex mu;
      const unsigned tw = std::min<unsigned>(n_threads, static_cast<unsigned>(E));
      std::vector<std::thread> workers;
      for (unsigned t = 0; t < tw; ++t) {
        workers.emplace_back([&]() {
          StepScratch ssc;
          ssc.cands.reserve(plan.d_model);
          std::vector<uint8_t> idx0(static_cast<size_t>(N * K)), idx_cur(static_cast<size_t>(N * K));
          std::vector<float> sc_full(static_cast<size_t>(N * K)), w0(static_cast<size_t>(N * K)),
              w_req(static_cast<size_t>(N * K));
          std::vector<uint8_t> col_idx(axis == 0 ? N : 0);
          std::vector<float> col_w0(axis == 0 ? N : 0), col_sc(axis == 0 ? N : 0);
          while (true) {
            const int64_t ex = next_e.fetch_add(1);
            if (ex >= E) break;
            uint8_t* wptr = data.data() + static_cast<size_t>(ex) * exp_w_bytes;
            const uint8_t* sptr = sc_all.data() + static_cast<size_t>(ex) * exp_s_bytes;
            for (int64_t g = 0; g < N * ng; ++g) {
              const float scale = g_ue8m0_lut[sptr[g]];
              const int64_t off = g * 32;
              for (int j = 0; j < 16; ++j) {
                const uint8_t b = wptr[g * 16 + j];
                const uint8_t s0 = kE2m1NibToSorted[b & 15u];
                const uint8_t s1 = kE2m1NibToSorted[b >> 4];
                idx0[off + 2 * j + 0] = s0; idx0[off + 2 * j + 1] = s1;
                sc_full[off + 2 * j + 0] = scale; sc_full[off + 2 * j + 1] = scale;
                w0[off + 2 * j + 0] = kE2m1SortedVal[s0] * scale;
                w0[off + 2 * j + 1] = kE2m1SortedVal[s1] * scale;
              }
            }
            GQuantMetrics gm{};
            uint32_t passes = plan.base_passes;
            while (true) {
              idx_cur = idx0;
              if (axis == 1) {
                for (int64_t r = 0; r < N; ++r)
                  grid_step_1d(idx_cur.data() + r * K, w0.data() + r * K, sc_full.data() + r * K,
                               static_cast<int>(K), kE2m1SortedVal, 14, dirs, static_cast<int>(passes), ssc);
              } else {
                for (int64_t c = 0; c < K; ++c) {
                  for (int64_t r = 0; r < N; ++r) {
                    const size_t p = static_cast<size_t>(r * K + c);
                    col_idx[r] = idx_cur[p]; col_w0[r] = w0[p]; col_sc[r] = sc_full[p];
                  }
                  grid_step_1d(col_idx.data(), col_w0.data(), col_sc.data(), static_cast<int>(N),
                               kE2m1SortedVal, 14, dirs, static_cast<int>(passes), ssc);
                  for (int64_t r = 0; r < N; ++r) idx_cur[static_cast<size_t>(r * K + c)] = col_idx[r];
                }
              }
              for (size_t p = 0; p < idx_cur.size(); ++p) w_req[p] = kE2m1SortedVal[idx_cur[p]] * sc_full[p];
              gm = eval_g_quant(w0.data(), w_req.data(), static_cast<int>(N), static_cast<int>(K),
                                axis, dirs, plan.max_dir_res, plan.max_rel_frob);
              if (gm.passed || passes >= plan.max_passes) break;
              passes = std::min(plan.max_passes, passes + 2u);
            }
            uint64_t chg = 0;
            for (size_t p = 0; p < idx_cur.size(); ++p) if (idx_cur[p] != idx0[p]) ++chg;
            for (int64_t g = 0; g < N * ng; ++g) {
              const int64_t off = g * 32;
              for (int j = 0; j < 16; ++j) {
                const uint8_t c0 = kE2m1SortedToNib[idx_cur[off + 2 * j + 0]];
                const uint8_t c1 = kE2m1SortedToNib[idx_cur[off + 2 * j + 1]];
                wptr[g * 16 + j] = static_cast<uint8_t>((c0 & 15u) | ((c1 & 15u) << 4));
              }
            }
            std::lock_guard<std::mutex> lk(mu);
            worst_sub = std::max(worst_sub, gm.sub_res);
            worst_frob = std::max(worst_frob, gm.rel_frob);
            if (!gm.passed) ++gq_fails;
            total_codes += idx_cur.size();
            changed_codes += chg;
          }
        });
      }
      for (auto& w : workers) w.join();
    }

    if (gq_fails > 0) {
      std::cerr << "[G-QUANT FAIL] " << e.key << " fails=" << gq_fails << " worst_sub=" << worst_sub
                << " worst_frob=" << worst_frob << "\n";
      if (fundo) std::fclose(fundo);
      std::fclose(fc);
      return 3;
    }

    if (!write_undo_record(fundo, e.offset, orig.data(), data.data(), data.size())) {
      std::cerr << "write_undo_record failed\n"; return 1;
    }
    if (::fseeko(fc, static_cast<off_t>(e.offset), SEEK_SET) != 0 ||
        !write_exact(fc, data.data(), data.size())) {
      std::cerr << "in-place write failed on " << e.key << "\n"; return 1;
    }
    ++edited_entries;
  }

  std::fclose(fc);
  if (fundo) {
    if (std::fclose(fundo) != 0 || std::rename(undo_tmp.c_str(), undo_path.c_str()) != 0) {
      std::perror("undo rename failed"); return 1;
    }
  }
  const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  const double pct_unch = total_codes ? (100.0 * (1.0 - static_cast<double>(changed_codes) / total_codes)) : 100.0;
  std::cout << "[rank-cache] OK rank=" << rank << "/" << world << " " << cache_path << " ("
            << edited_entries << " tensors, " << std::fixed << std::setprecision(1) << dt
            << "s | gq_fails=0 worst_sub_res=" << std::setprecision(5) << worst_sub
            << " worst_rel_frob=" << worst_frob << " unchanged=" << std::setprecision(2)
            << pct_unch << "%)\n";
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  init_luts();
  std::string in_path, out_path, plan_path, undo_path;
  bool self_test = false;
  bool rank_cache = false;
  bool restore_undo = false;
  uint32_t rank = 0, world = 4;
  unsigned n_threads = std::max(1u, std::thread::hardware_concurrency());

  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--in" && i + 1 < argc) in_path = argv[++i];
    else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
    else if (a == "--plan" && i + 1 < argc) plan_path = argv[++i];
    else if (a == "--undo" && i + 1 < argc) undo_path = argv[++i];
    else if (a == "--rank" && i + 1 < argc) rank = static_cast<uint32_t>(std::atoi(argv[++i]));
    else if (a == "--world" && i + 1 < argc) world = static_cast<uint32_t>(std::atoi(argv[++i]));
    else if (a == "--threads" && i + 1 < argc) n_threads = std::max(1, std::atoi(argv[++i]));
    else if (a == "--self-test") self_test = true;
    else if (a == "--rank-cache") rank_cache = true;
    else if (a == "--restore-undo") restore_undo = true;
  }
  if (self_test) {
    if (in_path.empty()) return 2;
    return run_self_test(in_path);
  }
  if (restore_undo) {
    if (in_path.empty() || undo_path.empty()) return 2;
    return run_restore_undo(in_path, undo_path);
  }
  if (rank_cache) {
    if (in_path.empty() || plan_path.empty()) return 2;
    return run_rank_cache_ablate(in_path, plan_path, undo_path, rank, world, n_threads);
  }
  if (in_path.empty() || out_path.empty() || plan_path.empty()) {
    std::cerr << "usage: abliterate_dsv41_native --in IN --out OUT --plan PLAN.bin [--threads N]\n";
    return 2;
  }

  AblationPlan plan;
  std::string err;
  if (!load_plan(plan_path, plan, err)) { std::cerr << err << "\n"; return 1; }

  const auto t0 = std::chrono::steady_clock::now();
  FILE* fin = std::fopen(in_path.c_str(), "rb");
  if (!fin) { std::perror(in_path.c_str()); return 1; }
  uint64_t hlen = 0;
  if (std::fread(&hlen, 8, 1, fin) != 1 || hlen == 0 || hlen > (64ull << 20)) { std::fclose(fin); return 1; }
  std::string hjson(hlen, '\0');
  if (std::fread(&hjson[0], 1, hlen, fin) != hlen) { std::fclose(fin); return 1; }
  const uint64_t data_base = 8ull + hlen;

  std::vector<std::string> key_order;
  std::map<std::string, TensorInfo> tensors;
  std::string meta_raw;
  if (!parse_safetensors_header(hjson, key_order, tensors, meta_raw, err)) {
    std::cerr << "header parse error: " << err << "\n"; std::fclose(fin); return 1;
  }

  struct WorkItem {
    std::string name;
    int layer;
    int axis;
    int kind;  // 0=BF16, 1=FP8, 2=MXFP4
    const std::vector<DirSpec>* dirs;
  };
  std::vector<WorkItem> items;
  for (const auto& name : key_order) {
    int l = -1, ax = -1, kind = -1;
    if (!classify_dsv41_tensor(name, tensors[name], l, ax, kind)) continue;
    const std::vector<DirSpec>* dp = (l < 0) ? &plan.head_dirs
                                             : (static_cast<uint32_t>(l) < plan.num_layers ? &plan.layer_dirs[l] : nullptr);
    if (!dp || dp->empty()) continue;
    items.push_back({name, l, ax, kind, dp});
  }

  if (items.empty()) {
    std::fclose(fin);
    std::cout << "[shard] UNTOUCHED (0 edited tensors): " << in_path << "\n";
    return 0;
  }

  // Read all work-item tensors + scales sequentially from fin first (safe for parallel processing)
  struct LoadedItem {
    WorkItem wi;
    std::vector<uint8_t> data;
    std::vector<uint8_t> scale;
  };
  std::vector<LoadedItem> loaded(items.size());
  for (size_t i = 0; i < items.size(); ++i) {
    loaded[i].wi = items[i];
    const auto& ti = tensors[items[i].name];
    loaded[i].data.resize(static_cast<size_t>(ti.end - ti.start));
    if (!read_exact(fin, data_base + ti.start, loaded[i].data.data(), loaded[i].data.size())) {
      std::fclose(fin); return 1;
    }
    if (items[i].kind == 1 || items[i].kind == 2) {
      const std::string sc_name = items[i].name.substr(0, items[i].name.size() - 6) + "scale";
      const auto& sti = tensors[sc_name];
      loaded[i].scale.resize(static_cast<size_t>(sti.end - sti.start));
      if (!read_exact(fin, data_base + sti.start, loaded[i].scale.data(), loaded[i].scale.size())) {
        std::fclose(fin); return 1;
      }
    }
  }

  // Process all items in parallel across n_threads (each shard has ~1,160 independent tensors!)
  std::atomic<size_t> next_i{0};
  std::mutex stat_mu;
  uint64_t gq_fails = 0, total_codes = 0, changed_codes = 0;
  double worst_sub = 0.0, worst_frob = 0.0;

  const unsigned tw = std::min<unsigned>(n_threads, static_cast<unsigned>(loaded.size()));
  std::vector<std::thread> workers;
  for (unsigned t = 0; t < tw; ++t) {
    workers.emplace_back([&]() {
      StepScratch sc;
      sc.cands.reserve(plan.d_model);
      while (true) {
        const size_t idx = next_i.fetch_add(1);
        if (idx >= loaded.size()) break;
        auto& li = loaded[idx];
        const auto& ti = tensors[li.wi.name];
        const auto& dirs = *li.wi.dirs;
        const int axis = li.wi.axis;

        if (li.wi.kind == 0) {
          // Exact BF16 projection
          const int64_t M = ti.shape[0], K = ti.shape[1];
          auto* bf = reinterpret_cast<uint16_t*>(li.data.data());
          const bool is_head = (li.wi.layer < 0);
          std::vector<double> dots(dirs.size());
          if (axis == 1) {
            for (int64_t r = 0; r < M; ++r) {
              if (is_head && (static_cast<uint32_t>(r) <= plan.lex_lo_max ||
                              static_cast<uint32_t>(r) >= plan.lex_hi_start)) {
                continue;  // Control-Boundary Lexotomy: keep exact stock row!
              }
              uint16_t* rowp = bf + static_cast<size_t>(r) * K;
              for (size_t j = 0; j < dirs.size(); ++j) {
                double d = 0.0;
                const float* u = dirs[j].u.data();
                for (int64_t k = 0; k < K; ++k) d += static_cast<double>(bf16_to_float(rowp[k])) * u[k];
                dots[j] = d * dirs[j].strength;
              }
              for (int64_t k = 0; k < K; ++k) {
                double v = bf16_to_float(rowp[k]);
                for (size_t j = 0; j < dirs.size(); ++j) v -= dots[j] * dirs[j].u[k];
                rowp[k] = float_to_bf16(static_cast<float>(v));
              }
            }
          }
          continue;
        }

        // Quantized tensor (kind=1 FP8 32x32, kind=2 MXFP4 1x32)
        const bool is_mxfp4 = (li.wi.kind == 2);
        const int64_t N = ti.shape[0];
        const int64_t K = is_mxfp4 ? (ti.shape[1] * 2) : ti.shape[1];
        const float* grid_vals = is_mxfp4 ? kE2m1SortedVal : g_fp8_sorted_val.data();
        const int max_grid = is_mxfp4 ? 14 : static_cast<int>(g_fp8_sorted_val.size() - 1);

        std::vector<uint8_t> idx0(static_cast<size_t>(N * K));
        std::vector<float> sc_full(static_cast<size_t>(N * K));
        std::vector<float> w0(static_cast<size_t>(N * K));

        if (is_mxfp4) {
          const int64_t ng = K / 32;
          for (int64_t g = 0; g < N * ng; ++g) {
            const float scale = g_ue8m0_lut[li.scale[g]];
            const int64_t off = g * 32;
            for (int j = 0; j < 16; ++j) {
              const uint8_t b = li.data[g * 16 + j];
              const uint8_t s0 = kE2m1NibToSorted[b & 15u];
              const uint8_t s1 = kE2m1NibToSorted[b >> 4];
              idx0[off + 2 * j + 0] = s0;
              idx0[off + 2 * j + 1] = s1;
              sc_full[off + 2 * j + 0] = scale;
              sc_full[off + 2 * j + 1] = scale;
              w0[off + 2 * j + 0] = kE2m1SortedVal[s0] * scale;
              w0[off + 2 * j + 1] = kE2m1SortedVal[s1] * scale;
            }
          }
        } else {
          const int64_t kb = (K + 31) / 32;
          for (int64_t r = 0; r < N; ++r) {
            for (int64_t c = 0; c < K; ++c) {
              const size_t p = static_cast<size_t>(r * K + c);
              const uint8_t sidx = g_fp8_u8_to_sorted[li.data[p]];
              const float scale = g_ue8m0_lut[li.scale[(r / 32) * kb + (c / 32)]];
              idx0[p] = sidx;
              sc_full[p] = scale;
              w0[p] = grid_vals[sidx] * scale;
            }
          }
        }

        // For FP8, initialize cur_idx from float-edited nearest E4M3 code (matches grid_quant.py),
        // then polish on grid! For MXFP4, start directly from idx0!
        std::vector<uint8_t> idx_init = idx0;
        if (!is_mxfp4) {
          std::vector<double> dots(dirs.size());
          if (axis == 1) {
            for (int64_t r = 0; r < N; ++r) {
              for (size_t j = 0; j < dirs.size(); ++j) {
                double d = 0.0;
                for (int64_t c = 0; c < K; ++c) d += static_cast<double>(w0[r * K + c]) * dirs[j].u[c];
                dots[j] = d * dirs[j].strength;
              }
              for (int64_t c = 0; c < K; ++c) {
                const size_t p = static_cast<size_t>(r * K + c);
                double we = w0[p];
                for (size_t j = 0; j < dirs.size(); ++j) we -= dots[j] * dirs[j].u[c];
                const float scv = sc_full[p];
                idx_init[p] = (scv > 0.0f) ? nearest_fp8_sorted_idx(static_cast<float>(we / scv)) : idx0[p];
              }
            }
          } else {
            for (int64_t c = 0; c < K; ++c) {
              for (size_t j = 0; j < dirs.size(); ++j) {
                double d = 0.0;
                for (int64_t r = 0; r < N; ++r) d += static_cast<double>(w0[r * K + c]) * dirs[j].u[r];
                dots[j] = d * dirs[j].strength;
              }
              for (int64_t r = 0; r < N; ++r) {
                const size_t p = static_cast<size_t>(r * K + c);
                double we = w0[p];
                for (size_t j = 0; j < dirs.size(); ++j) we -= dots[j] * dirs[j].u[r];
                const float scv = sc_full[p];
                idx_init[p] = (scv > 0.0f) ? nearest_fp8_sorted_idx(static_cast<float>(we / scv)) : idx0[p];
              }
            }
          }
        }

        std::vector<uint8_t> idx_cur;
        std::vector<float> w_req(static_cast<size_t>(N * K));
        std::vector<uint8_t> col_idx;
        std::vector<float> col_w0, col_sc;
        if (axis == 0) {
          col_idx.resize(static_cast<size_t>(N));
          col_w0.resize(static_cast<size_t>(N));
          col_sc.resize(static_cast<size_t>(N));
        }

        GQuantMetrics gm{};
        uint32_t passes = plan.base_passes;
        while (true) {
          idx_cur = idx_init;
          if (axis == 1) {
            for (int64_t r = 0; r < N; ++r) {
              const size_t off = static_cast<size_t>(r * K);
              grid_step_1d(idx_cur.data() + off, w0.data() + off, sc_full.data() + off,
                           static_cast<int>(K), grid_vals, max_grid, dirs, static_cast<int>(passes), sc);
            }
          } else {
            for (int64_t c = 0; c < K; ++c) {
              for (int64_t r = 0; r < N; ++r) {
                const size_t p = static_cast<size_t>(r * K + c);
                col_idx[r] = idx_cur[p]; col_w0[r] = w0[p]; col_sc[r] = sc_full[p];
              }
              grid_step_1d(col_idx.data(), col_w0.data(), col_sc.data(),
                           static_cast<int>(N), grid_vals, max_grid, dirs, static_cast<int>(passes), sc);
              for (int64_t r = 0; r < N; ++r) idx_cur[static_cast<size_t>(r * K + c)] = col_idx[r];
            }
          }
          for (size_t p = 0; p < idx_cur.size(); ++p) w_req[p] = grid_vals[idx_cur[p]] * sc_full[p];
          gm = eval_g_quant(w0.data(), w_req.data(), static_cast<int>(N), static_cast<int>(K),
                            axis, dirs, plan.max_dir_res, plan.max_rel_frob);
          if (gm.passed || passes >= plan.max_passes) break;
          passes = std::min(plan.max_passes, passes + 2u);
        }

        uint64_t chg = 0;
        for (size_t p = 0; p < idx_cur.size(); ++p) if (idx_cur[p] != idx0[p]) ++chg;
        if (is_mxfp4) {
          const int64_t ng = K / 32;
          for (int64_t g = 0; g < N * ng; ++g) {
            const int64_t off = g * 32;
            for (int j = 0; j < 16; ++j) {
              const uint8_t c0 = kE2m1SortedToNib[idx_cur[off + 2 * j + 0]];
              const uint8_t c1 = kE2m1SortedToNib[idx_cur[off + 2 * j + 1]];
              li.data[g * 16 + j] = static_cast<uint8_t>((c0 & 15u) | ((c1 & 15u) << 4));
            }
          }
        } else {
          for (size_t p = 0; p < idx_cur.size(); ++p) li.data[p] = g_fp8_sorted_code[idx_cur[p]];
        }

        std::lock_guard<std::mutex> lk(stat_mu);
        worst_sub = std::max(worst_sub, gm.sub_res);
        worst_frob = std::max(worst_frob, gm.rel_frob);
        if (!gm.passed) ++gq_fails;
        total_codes += idx_cur.size();
        changed_codes += chg;
      }
    });
  }
  for (auto& w : workers) w.join();

  if (gq_fails > 0) {
    std::fclose(fin);
    std::cerr << "[G-QUANT FAIL] " << in_path << ": " << gq_fails
              << " tensors failed (worst_sub=" << worst_sub << ", worst_frob=" << worst_frob << ")\n";
    return 3;
  }

  std::map<std::string, std::vector<uint8_t>*> edited_map;
  for (auto& li : loaded) edited_map[li.wi.name] = &li.data;

  const std::string tmp_path = out_path + ".tmp";
  FILE* fout = std::fopen(tmp_path.c_str(), "wb");
  if (!fout) { std::perror(tmp_path.c_str()); std::fclose(fin); return 1; }
  if (!write_exact(fout, &hlen, 8) || !write_exact(fout, hjson.data(), hlen)) {
    std::fclose(fin); std::fclose(fout); return 1;
  }

  std::vector<const TensorInfo*> by_off;
  by_off.reserve(key_order.size());
  for (const auto& k : key_order) by_off.push_back(&tensors[k]);
  std::sort(by_off.begin(), by_off.end(), [](const TensorInfo* a, const TensorInfo* b) { return a->start < b->start; });

  std::vector<uint8_t> copy_buf(16ull << 20);
  for (const TensorInfo* ti : by_off) {
    const uint64_t nb = ti->end - ti->start;
    auto it = edited_map.find(ti->name);
    if (it != edited_map.end()) {
      if (it->second->size() != nb || !write_exact(fout, it->second->data(), nb)) {
        std::fclose(fin); std::fclose(fout); return 1;
      }
    } else {
      if (::fseeko(fin, static_cast<off_t>(data_base + ti->start), SEEK_SET) != 0) {
        std::fclose(fin); std::fclose(fout); return 1;
      }
      uint64_t rem = nb;
      while (rem > 0) {
        const size_t chunk = static_cast<size_t>(std::min<uint64_t>(rem, copy_buf.size()));
        if (std::fread(copy_buf.data(), 1, chunk, fin) != chunk || !write_exact(fout, copy_buf.data(), chunk)) {
          std::fclose(fin); std::fclose(fout); return 1;
        }
        rem -= chunk;
      }
    }
  }
  std::fclose(fin);
  if (std::fclose(fout) != 0 || std::rename(tmp_path.c_str(), out_path.c_str()) != 0) {
    std::perror("atomic rename failed"); return 1;
  }
  const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  const double pct_unch = total_codes ? (100.0 * (1.0 - static_cast<double>(changed_codes) / total_codes)) : 100.0;
  std::cout << "[shard] OK " << out_path << " (" << loaded.size() << " edited, "
            << std::fixed << std::setprecision(1) << dt << "s | worst_sub_res="
            << std::setprecision(5) << worst_sub << " worst_rel_frob=" << worst_frob
            << " unchanged=" << std::setprecision(2) << pct_unch << "%)\n";
  return 0;
}
