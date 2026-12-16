// Blackfold Native Grid-Aware Abliteration Engine for Inkling-2-Small (BF_NF3_G32 + NVFP4 + BF16)
//
// Faithful C++17 96-core port of grid_quant.py's discrete stepping projection (_grid_step_axis0):
//   - Streams ONE safetensors shard at a time (< 16 GiB RAM, atomic .tmp -> rename).
//   - Supports BOTH residual writers (axis=0: wo_ud BF16, w2 NF3_G32/NVFP4) AND residual readers
//     (axis=1: wq_du, gate_attn, wk_dv, wv_dv, wr_du, attn_sink_proj, k/v_sconv.weight_proj,
//      mlp.gate, w13 NF3_G32/NVFP4, unembed BF16).
//   - Keeps 100% of block scales, per-expert amax, and outer_scale_denominator bit-identical.
//   - Control-Boundary Lexotomy: restores exact stock unembed rows for all token IDs >= lex_start
//     (199998..201023, covering every Inkling-2 special/control/thinking/EOS/tool token).
//   - Built-in --self-test asserting exact 0.000e+00 lossless round-trip on NF3_G32, NVFP4, BF16.
//   - Built-in exact multi-direction G-QUANT gate (sub_res <= 0.05, rel_frob <= 0.15) with
//     automatic pass bump (2 -> 4 -> 6) on high-norm experts.
//
// Build on x42 (FreeBSD):
//   clang++ -O3 -std=c++17 -pthread tools/abliterate_inkling2_nf3.cpp -o abliterate_inkling2_nf3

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

// --- Lookup tables ---
static float g_e4m3_lut[256];

// Sorted 8-level BF_NF3_G32 grid and bidirectional code maps.
// Bit 2 = sign (1=neg), bits 0..1 = mag idx {0.095, 0.320, 0.600, 1.000}.
// Code -> value: 0:+0.095, 1:+0.320, 2:+0.600, 3:+1.000, 4:-0.095, 5:-0.320, 6:-0.600, 7:-1.000
static constexpr float kNf3SortedVal[8] = {
    -1.000f, -0.600f, -0.320f, -0.095f, 0.095f, 0.320f, 0.600f, 1.000f};
static constexpr uint8_t kNf3CodeToSorted[8] = {4, 5, 6, 7, 3, 2, 1, 0};
static constexpr uint8_t kNf3SortedToCode[8] = {7, 6, 5, 4, 0, 1, 2, 3};

// Sorted 15-level NVFP4 E2M1 grid and bidirectional nibble maps.
// Nibble 8 (-0.0) maps to sorted index 7 (0.0), and sorted index 7 writes nibble 0 (+0.0).
static constexpr float kE2m1SortedVal[15] = {
    -6.0f, -4.0f, -3.0f, -2.0f, -1.5f, -1.0f, -0.5f, 0.0f,
     0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f};
static constexpr uint8_t kE2m1NibToSorted[16] = {
    7, 8, 9, 10, 11, 12, 13, 14, 7, 6, 5, 4, 3, 2, 1, 0};
static constexpr uint8_t kE2m1SortedToNib[15] = {
    15, 14, 13, 12, 11, 10, 9, 0, 1, 2, 3, 4, 5, 6, 7};

void init_luts() {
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

// Unpack 12 bytes -> 32 NF3 3-bit codes (exact inverse of pack32_nf3 in requant_inkling2_nf3.cpp).
inline void unpack32_nf3(const uint8_t in[12], uint8_t c[32]) {
  for (int q = 0; q < 4; ++q) {
    const uint32_t w = static_cast<uint32_t>(in[q * 3 + 0]) |
                       (static_cast<uint32_t>(in[q * 3 + 1]) << 8) |
                       (static_cast<uint32_t>(in[q * 3 + 2]) << 16);
    uint8_t* p = c + q * 8;
    p[0] = static_cast<uint8_t>(w & 7u);
    p[1] = static_cast<uint8_t>((w >> 3) & 7u);
    p[2] = static_cast<uint8_t>((w >> 6) & 7u);
    p[3] = static_cast<uint8_t>((w >> 9) & 7u);
    p[4] = static_cast<uint8_t>((w >> 12) & 7u);
    p[5] = static_cast<uint8_t>((w >> 15) & 7u);
    p[6] = static_cast<uint8_t>((w >> 18) & 7u);
    p[7] = static_cast<uint8_t>((w >> 21) & 7u);
  }
}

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

// --- Safetensors Header Parser (preserves exact key order & __metadata__) ---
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
    if (i < s.size() && s[i] == c) { ++i; return true; }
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
  bool skip(std::string* raw_out = nullptr) {
    ws();
    size_t st = i;
    if (i >= s.size()) return false;
    char c = s[i];
    if (c == '"') {
      std::string d;
      if (!str(d)) return false;
      if (raw_out) *raw_out = s.substr(st, i - st);
      return true;
    }
    if (c == '{') {
      ++i;
      if (eat('}')) {
        if (raw_out) *raw_out = s.substr(st, i - st);
        return true;
      }
      while (true) {
        std::string k;
        if (!str(k) || !eat(':') || !skip()) return false;
        if (eat(',')) continue;
        if (!eat('}')) return false;
        if (raw_out) *raw_out = s.substr(st, i - st);
        return true;
      }
    }
    if (c == '[') {
      ++i;
      if (eat(']')) {
        if (raw_out) *raw_out = s.substr(st, i - st);
        return true;
      }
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

bool parse_safetensors_header(const std::string& json,
                              std::vector<std::string>& key_order,
                              std::map<std::string, TensorInfo>& out,
                              std::string& metadata_raw,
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

// --- Abliteration Plan Binary Format ("BFAB0001") ---
struct DirSpec {
  float strength = 1.0f;
  std::vector<float> u;  // unit vector [d_model]
};

struct LayerPlan {
  // roles: 0=attn_writer(wo_ud), 1=mlp_writer(w2), 2=attn_reader, 3=mlp_reader(w13,gate)
  std::vector<DirSpec> roles[4];
};

struct AblationPlan {
  uint32_t d_model = 4608;
  uint32_t num_layers = 48;
  uint32_t lexotomy_start_id = 199998;
  float max_dir_res = 0.05f;
  float max_rel_frob = 0.15f;
  uint32_t base_passes = 2;
  uint32_t max_passes = 6;
  std::vector<LayerPlan> layers;
  std::vector<DirSpec> unembed_dirs;
  // Optional Control-Boundary Lexotomy scaling on specific token IDs (e.g. <|end_message|>)
  std::vector<std::pair<uint32_t, float>> lex_scales;
};

bool load_plan(const std::string& path, AblationPlan& plan, std::string& err) {
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) { err = "cannot open plan " + path; return false; }
  char magic[8]{};
  if (std::fread(magic, 1, 8, f) != 8 || std::memcmp(magic, "BFAB0001", 8) != 0) {
    std::fclose(f);
    err = "invalid plan magic";
    return false;
  }
  auto rd_u32 = [&](uint32_t& v) { return std::fread(&v, 4, 1, f) == 1; };
  auto rd_f32 = [&](float& v) { return std::fread(&v, 4, 1, f) == 1; };
  if (!rd_u32(plan.d_model) || !rd_u32(plan.num_layers) || !rd_u32(plan.lexotomy_start_id) ||
      !rd_f32(plan.max_dir_res) || !rd_f32(plan.max_rel_frob) ||
      !rd_u32(plan.base_passes) || !rd_u32(plan.max_passes)) {
    std::fclose(f);
    err = "truncated plan header";
    return false;
  }
  auto rd_dirs = [&](std::vector<DirSpec>& dst) -> bool {
    uint32_t k = 0;
    if (!rd_u32(k)) return false;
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
  plan.layers.resize(plan.num_layers);
  for (uint32_t l = 0; l < plan.num_layers; ++l) {
    for (int r = 0; r < 4; ++r) {
      if (!rd_dirs(plan.layers[l].roles[r])) {
        std::fclose(f);
        err = "truncated layer plan";
        return false;
      }
    }
  }
  if (!rd_dirs(plan.unembed_dirs)) { std::fclose(f); err = "truncated unembed plan"; return false; }
  uint32_t n_lex = 0;
  if (!rd_u32(n_lex)) { std::fclose(f); err = "truncated lex scales"; return false; }
  plan.lex_scales.resize(n_lex);
  for (uint32_t i = 0; i < n_lex; ++i) {
    uint32_t tid = 0;
    float sc = 1.0f;
    if (!rd_u32(tid) || !rd_f32(sc)) { std::fclose(f); err = "truncated lex scale item"; return false; }
    plan.lex_scales[i] = {tid, sc};
  }
  std::fclose(f);
  return true;
}

// --- Fast Exact Discrete Grid Stepping Solver (1D vector of length D along sorted LUT) ---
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

// Solves exact discrete stepping on a single vector cur_idx[0..D-1] with scales[0..D-1]
// against `dirs` (orthonormal unit vectors of length D), returning modified cur_idx in-place.
void grid_step_1d(uint8_t* cur_idx, const float* w0, const float* scales, int D,
                  const float* grid_vals, int max_grid_idx,
                  const std::vector<DirSpec>& dirs, int n_passes,
                  StepScratch& sc) {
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
        if (d_val == 0.0f) continue;
        const float s_val = scales[i];
        if (s_val <= 0.0f) continue;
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

      // Exact top-K fast path: select top 256 by eff in O(D); fall back to full sort only if needed.
      auto cmp_eff = [](const Cand& a, const Cand& b) { return a.eff > b.eff; };
      size_t limit = sc.cands.size();
      if (limit > 256) {
        std::nth_element(sc.cands.begin(), sc.cands.begin() + 256, sc.cands.end(), cmp_eff);
        double sum256 = 0.0;
        for (size_t k = 0; k < 256; ++k) sum256 += sc.cands[k].contrib;
        if (sum256 >= static_cast<double>(need)) {
          limit = 256;
        }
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

      // Exact residual polish: when the next highest-efficiency step overshoots `need`,
      // scan remaining candidates for a smaller step that strictly reduces |rem_left|.
      if (crossed) {
        const double rem_left = static_cast<double>(need) - (cs - sc.cands[cross_k].contrib);
        double best_err = rem_left;
        size_t best_idx = sc.cands.size();
        // First check the crossing candidate itself
        const double cross_err = std::fabs(sc.cands[cross_k].contrib - rem_left);
        if (cross_err < best_err) {
          best_err = cross_err;
          best_idx = cross_k;
        }
        // Scan all remaining unpicked candidates (cross_k+1 .. sc.cands.size())
        for (size_t j = cross_k + 1; j < sc.cands.size(); ++j) {
          const double c = sc.cands[j].contrib;
          if (c < 2.0 * rem_left) {
            const double err = std::fabs(c - rem_left);
            if (err < best_err - 1e-12) {
              best_err = err;
              best_idx = j;
            }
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
  uint64_t changed_codes = 0;
  uint64_t total_codes = 0;
  bool passed = true;
};

// Exact multi-direction G-QUANT check on a single expert [N, K] (axis=0 -> D=N, axis=1 -> D=K).
GQuantMetrics eval_g_quant_expert(const float* w0, const float* w_req, int N, int K, int axis,
                                  const std::vector<DirSpec>& dirs,
                                  float max_dir_res, float max_rel_frob) {
  const size_t R = dirs.size();
  double edit_sq = 0.0;
  double res_sq = 0.0;
  double diff_sq = 0.0;
  double wedit_sq = 0.0;

  if (axis == 1) {
    // D = K; each row r in [0..N)
    std::vector<double> c0(R), creq(R);
    for (int row = 0; row < N; ++row) {
      const float* r0 = w0 + static_cast<size_t>(row) * K;
      const float* rq = w_req + static_cast<size_t>(row) * K;
      for (size_t j = 0; j < R; ++j) {
        const float* du = dirs[j].u.data();
        double d0 = 0.0, dq = 0.0;
        for (int k = 0; k < K; ++k) {
          d0 += static_cast<double>(r0[k]) * du[k];
          dq += static_cast<double>(rq[k]) * du[k];
        }
        c0[j] = d0;
        creq[j] = dq;
        const double l = dirs[j].strength;
        const double e = l * d0;
        const double tc = (1.0 - l) * d0;
        edit_sq += e * e;
        res_sq += (dq - tc) * (dq - tc);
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
    // axis == 0: D = N; each col c in [0..K)
    std::vector<double> c0(R), creq(R);
    for (int col = 0; col < K; ++col) {
      for (size_t j = 0; j < R; ++j) {
        const float* du = dirs[j].u.data();
        double d0 = 0.0, dq = 0.0;
        for (int row = 0; row < N; ++row) {
          const size_t idx = static_cast<size_t>(row) * K + col;
          d0 += static_cast<double>(du[row]) * w0[idx];
          dq += static_cast<double>(du[row]) * w_req[idx];
        }
        c0[j] = d0;
        creq[j] = dq;
        const double l = dirs[j].strength;
        const double e = l * d0;
        const double tc = (1.0 - l) * d0;
        edit_sq += e * e;
        res_sq += (dq - tc) * (dq - tc);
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

// --- Self-test: assert exact 0.000e+00 lossless round-trip on shard ---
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
    std::fclose(fin);
    return 1;
  }

  double max_err_nf3 = 0.0, max_err_nvfp4 = 0.0, max_err_bf16 = 0.0;
  int n_nf3 = 0, n_nvfp4 = 0, n_bf16 = 0;
  uint64_t byte_diffs = 0;

  for (const auto& name : order) {
    const auto& ti = tensors[name];
    if (ti.dtype == "BF16" && ti.shape.size() == 2 && n_bf16 < 4) {
      const size_t nbytes = static_cast<size_t>(ti.end - ti.start);
      std::vector<uint16_t> buf(nbytes / 2);
      if (!read_exact(fin, base + ti.start, buf.data(), nbytes)) return 1;
      for (size_t i = 0; i < buf.size(); ++i) {
        const float f = bf16_to_float(buf[i]);
        const uint16_t rt = float_to_bf16(f);
        if (rt != buf[i]) ++byte_diffs;
        max_err_bf16 = std::max<double>(max_err_bf16, std::fabs(f - bf16_to_float(rt)));
      }
      ++n_bf16;
    } else if (ti.dtype == "U8" && ti.shape.size() == 3 &&
               (name.find("mlp.experts.w13_weight") != std::string::npos ||
                name.find("mlp.experts.w2_weight") != std::string::npos) &&
               name.rfind("_scale") == std::string::npos) {
      const std::string sc_name = name + "_scale";
      const std::string am_name = name + "_amax";
      const std::string dn_name = name + "_outer_scale_denominator";
      if (!tensors.count(sc_name) || !tensors.count(am_name) || !tensors.count(dn_name)) continue;
      float den = 0.0f;
      if (!read_exact(fin, base + tensors[dn_name].start, &den, 4)) return 1;
      const bool is_nf3 = (std::fabs(den - 448.0f) < 1.0f);
      const int64_t N = ti.shape[1];
      const int64_t row_bytes = ti.shape[2];
      const int64_t K = is_nf3 ? (row_bytes * 8 / 3) : (row_bytes * 2);
      const int64_t grp = is_nf3 ? 32 : 16;
      const int64_t ng = K / grp;
      // Test first 4 experts
      const int64_t E_test = std::min<int64_t>(ti.shape[0], 4);
      std::vector<float> amax(ti.shape[0]);
      if (!read_exact(fin, base + tensors[am_name].start, amax.data(), amax.size() * 4)) return 1;
      const size_t exp_code_bytes = static_cast<size_t>(N * row_bytes);
      const size_t exp_sc_bytes = static_cast<size_t>(N * ng);
      std::vector<uint8_t> codes(exp_code_bytes), rt_codes(exp_code_bytes), sc(exp_sc_bytes);
      for (int64_t e = 0; e < E_test; ++e) {
        if (!read_exact(fin, base + ti.start + e * exp_code_bytes, codes.data(), exp_code_bytes)) return 1;
        if (!read_exact(fin, base + tensors[sc_name].start + e * exp_sc_bytes, sc.data(), exp_sc_bytes)) return 1;
        const float outer = round_bf16(amax[e]) / round_bf16(den);
        if (is_nf3) {
          uint8_t c32[32], c32_rt[32];
          for (int64_t g = 0; g < N * ng; ++g) {
            const float sq = g_e4m3_lut[sc[g]] * outer;
            unpack32_nf3(codes.data() + g * 12, c32);
            for (int j = 0; j < 32; ++j) {
              const uint8_t sidx = kNf3CodeToSorted[c32[j]];
              const uint8_t c_back = kNf3SortedToCode[sidx];
              c32_rt[j] = c_back;
              const float v0 = kNf3SortedVal[sidx] * sq;
              const float v1 = kNf3SortedVal[kNf3CodeToSorted[c_back]] * sq;
              max_err_nf3 = std::max<double>(max_err_nf3, std::fabs(v0 - v1));
            }
            pack32_nf3(c32_rt, rt_codes.data() + g * 12);
          }
          for (size_t i = 0; i < exp_code_bytes; ++i) {
            if (codes[i] != rt_codes[i]) ++byte_diffs;
          }
          ++n_nf3;
        } else {
          for (int64_t g = 0; g < N * ng; ++g) {
            const float sq = g_e4m3_lut[sc[g]] * outer;
            for (int j = 0; j < 8; ++j) {
              const uint8_t b = codes[g * 8 + j];
              const uint8_t s0 = kE2m1NibToSorted[b & 15u];
              const uint8_t s1 = kE2m1NibToSorted[b >> 4];
              const uint8_t nb = static_cast<uint8_t>(kE2m1SortedToNib[s0] | (kE2m1SortedToNib[s1] << 4));
              rt_codes[g * 8 + j] = nb;
              const uint8_t s0_rt = kE2m1NibToSorted[nb & 15u];
              const uint8_t s1_rt = kE2m1NibToSorted[nb >> 4];
              if (s0_rt != s0 || s1_rt != s1) ++byte_diffs;
              const float v0 = kE2m1SortedVal[s0] * sq;
              const float v0_rt = kE2m1SortedVal[s0_rt] * sq;
              const float v1 = kE2m1SortedVal[s1] * sq;
              const float v1_rt = kE2m1SortedVal[s1_rt] * sq;
              max_err_nvfp4 = std::max<double>(
                  max_err_nvfp4,
                  std::max(std::fabs(v0 - v0_rt), std::fabs(v1 - v1_rt)));
            }
          }
          ++n_nvfp4;
        }
      }
    }
  }
  std::fclose(fin);
  std::cout << "[self-test] " << shard_path
            << " | nf3_checked=" << n_nf3 << " max_err=" << std::scientific << max_err_nf3
            << " | nvfp4_checked=" << n_nvfp4 << " max_err=" << max_err_nvfp4
            << " | bf16_checked=" << n_bf16 << " max_err=" << max_err_bf16
            << " | nf3/bf16_byte_diffs=" << byte_diffs << "\n";
  if (max_err_nf3 != 0.0 || max_err_nvfp4 != 0.0 || max_err_bf16 != 0.0 || byte_diffs != 0) {
    std::cerr << "[self-test] FAILED lossless round-trip!\n";
    return 1;
  }
  std::cout << "[self-test] PASS (exact 0.000e+00 lossless round-trip)\n";
  return 0;
}

// Classify tensor for ablation: returns true if modified, sets layer, role (0..3 or 4=unembed), axis (0 or 1), is_expert.
bool classify_tensor(const std::string& name, int& layer_out, int& role_out, int& axis_out, bool& is_expert) {
  is_expert = false;
  if (name == "model.llm.unembed.weight") {
    layer_out = -1;
    role_out = 4;
    axis_out = 1;
    return true;
  }
  const std::string pfx = "model.llm.layers.";
  if (name.rfind(pfx, 0) != 0) return false;
  const size_t dot = name.find('.', pfx.size());
  if (dot == std::string::npos) return false;
  layer_out = std::atoi(name.substr(pfx.size(), dot - pfx.size()).c_str());
  const std::string rest = name.substr(dot + 1);

  if (rest == "attn.wo_ud.weight") { role_out = 0; axis_out = 0; return true; }
  if (rest == "mlp.experts.w2_weight") { role_out = 1; axis_out = 0; is_expert = true; return true; }
  if (rest == "attn.wq_du.weight" || rest == "attn.gate_attn.weight" ||
      rest == "attn.wk_dv.weight" || rest == "attn.wv_dv.weight" ||
      rest == "attn.wr_du.weight" || rest == "attn.attn_sink_proj.weight" ||
      rest == "attn.k_sconv.weight_proj" || rest == "attn.v_sconv.weight_proj") {
    role_out = 2; axis_out = 1; return true;
  }
  if (rest == "mlp.gate.weight") { role_out = 3; axis_out = 1; return true; }
  if (rest == "mlp.experts.w13_weight") { role_out = 3; axis_out = 1; is_expert = true; return true; }
  return false;
}

}  // namespace

int main(int argc, char** argv) {
  init_luts();
  std::string in_path, out_path, plan_path;
  bool self_test = false;
  unsigned n_threads = std::max(1u, std::thread::hardware_concurrency());

  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--in" && i + 1 < argc) in_path = argv[++i];
    else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
    else if (a == "--plan" && i + 1 < argc) plan_path = argv[++i];
    else if (a == "--threads" && i + 1 < argc) n_threads = std::max(1, std::atoi(argv[++i]));
    else if (a == "--self-test") self_test = true;
  }

  if (self_test) {
    if (in_path.empty()) {
      std::cerr << "usage: abliterate_inkling2_nf3 --self-test --in SHARD.safetensors\n";
      return 2;
    }
    return run_self_test(in_path);
  }
  if (in_path.empty() || out_path.empty() || plan_path.empty()) {
    std::cerr << "usage: abliterate_inkling2_nf3 --in IN.safetensors --out OUT.safetensors --plan PLAN.bin [--threads N]\n";
    return 2;
  }

  AblationPlan plan;
  std::string err;
  if (!load_plan(plan_path, plan, err)) {
    std::cerr << "load_plan failed: " << err << "\n";
    return 1;
  }

  const auto t0 = std::chrono::steady_clock::now();
  FILE* fin = std::fopen(in_path.c_str(), "rb");
  if (!fin) { std::perror(in_path.c_str()); return 1; }
  uint64_t hlen = 0;
  if (std::fread(&hlen, 8, 1, fin) != 1 || hlen == 0 || hlen > (64ull << 20)) {
    std::cerr << "invalid header len\n";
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

  std::vector<std::string> key_order;
  std::map<std::string, TensorInfo> tensors;
  std::string metadata_raw;
  if (!parse_safetensors_header(hjson, key_order, tensors, metadata_raw, err)) {
    std::cerr << "header parse error: " << err << "\n";
    std::fclose(fin);
    return 1;
  }

  // Determine which tensors in this shard are actually modified.
  std::map<std::string, std::vector<uint8_t>> edited_bytes;
  uint64_t total_gquant_fails = 0;
  double worst_sub_res = 0.0, worst_rel_frob = 0.0;
  uint64_t total_codes = 0, total_changed = 0;
  int edited_tensor_count = 0;

  for (const auto& name : key_order) {
    const TensorInfo& ti = tensors[name];
    int layer = -1, role = -1, axis = -1;
    bool is_expert = false;
    if (!classify_tensor(name, layer, role, axis, is_expert)) continue;

    const std::vector<DirSpec>* dirs_ptr = nullptr;
    if (role == 4) {
      dirs_ptr = &plan.unembed_dirs;
    } else if (layer >= 0 && static_cast<uint32_t>(layer) < plan.num_layers) {
      dirs_ptr = &plan.layers[layer].roles[role];
    }
    if (!dirs_ptr || dirs_ptr->empty()) continue;
    const auto& dirs = *dirs_ptr;
    ++edited_tensor_count;

    if (!is_expert) {
      // Exact BF16 projection ([M, K])
      if (ti.dtype != "BF16" || ti.shape.size() != 2) {
        std::cerr << "unexpected BF16 tensor format for " << name << "\n";
        std::fclose(fin);
        return 1;
      }
      const int64_t M = ti.shape[0];
      const int64_t K = ti.shape[1];
      const size_t nbytes = static_cast<size_t>(ti.end - ti.start);
      std::vector<uint8_t> raw(nbytes);
      if (!read_exact(fin, data_base + ti.start, raw.data(), nbytes)) {
        std::cerr << "read failed: " << name << "\n";
        std::fclose(fin);
        return 1;
      }
      auto* bf = reinterpret_cast<uint16_t*>(raw.data());
      std::vector<uint16_t> orig_lex;
      const bool is_unembed = (role == 4);
      if (is_unembed && plan.lexotomy_start_id < static_cast<uint32_t>(M)) {
        const size_t lex_rows = static_cast<size_t>(M - plan.lexotomy_start_id);
        orig_lex.assign(bf + static_cast<size_t>(plan.lexotomy_start_id) * K,
                        bf + static_cast<size_t>(M) * K);
        (void)lex_rows;
      }

      std::atomic<int64_t> next_work{0};
      const int64_t n_work = (axis == 1) ? M : K;
      const unsigned tw = std::min<unsigned>(n_threads, static_cast<unsigned>(std::max<int64_t>(1, n_work)));
      std::vector<std::thread> workers;
      std::atomic<uint64_t> edit_bits_changed{0};

      for (unsigned t = 0; t < tw; ++t) {
        workers.emplace_back([&]() {
          std::vector<double> dots(dirs.size());
          std::vector<float> col_buf;
          if (axis == 0) col_buf.resize(static_cast<size_t>(M));
          while (true) {
            const int64_t idx = next_work.fetch_add(1);
            if (idx >= n_work) break;
            if (axis == 1) {
              // Row `idx` of length K == d_model
              uint16_t* rowp = bf + static_cast<size_t>(idx) * K;
              for (size_t r = 0; r < dirs.size(); ++r) {
                double d = 0.0;
                const float* u = dirs[r].u.data();
                for (int64_t k = 0; k < K; ++k) d += static_cast<double>(bf16_to_float(rowp[k])) * u[k];
                dots[r] = d * dirs[r].strength;
              }
              for (int64_t k = 0; k < K; ++k) {
                double v = bf16_to_float(rowp[k]);
                for (size_t r = 0; r < dirs.size(); ++r) v -= dots[r] * dirs[r].u[k];
                rowp[k] = float_to_bf16(static_cast<float>(v));
              }
            } else {
              // Column `idx` of height M == d_model
              for (int64_t m = 0; m < M; ++m) col_buf[m] = bf16_to_float(bf[static_cast<size_t>(m) * K + idx]);
              for (size_t r = 0; r < dirs.size(); ++r) {
                double d = 0.0;
                const float* u = dirs[r].u.data();
                for (int64_t m = 0; m < M; ++m) d += static_cast<double>(col_buf[m]) * u[m];
                dots[r] = d * dirs[r].strength;
              }
              for (int64_t m = 0; m < M; ++m) {
                double v = col_buf[m];
                for (size_t r = 0; r < dirs.size(); ++r) v -= dots[r] * dirs[r].u[m];
                bf[static_cast<size_t>(m) * K + idx] = float_to_bf16(static_cast<float>(v));
              }
            }
          }
        });
      }
      for (auto& w : workers) w.join();
      (void)edit_bits_changed;

      // Control-Boundary Lexotomy: restore exact stock control rows + optional gentle scaling.
      if (is_unembed && !orig_lex.empty()) {
        std::memcpy(bf + static_cast<size_t>(plan.lexotomy_start_id) * K,
                    orig_lex.data(), orig_lex.size() * sizeof(uint16_t));
        for (const auto& [tid, sc] : plan.lex_scales) {
          if (tid < static_cast<uint32_t>(M) && std::fabs(sc - 1.0f) > 1e-6f) {
            uint16_t* rowp = bf + static_cast<size_t>(tid) * K;
            for (int64_t k = 0; k < K; ++k) rowp[k] = float_to_bf16(bf16_to_float(rowp[k]) * sc);
          }
        }
      }

      edited_bytes[name] = std::move(raw);
      std::cout << "  [BF16] " << name << " axis=" << axis << " dirs=" << dirs.size()
                << (is_unembed ? " (Lexotomy >= " + std::to_string(plan.lexotomy_start_id) + ")" : "")
                << "\n";
      continue;
    }

    // --- Expert Grid-Aware Discrete Projection (NF3_G32 or NVFP4, scales 100% fixed) ---
    const std::string sc_name = name + "_scale";
    const std::string am_name = name + "_amax";
    const std::string dn_name = name + "_outer_scale_denominator";
    if (!tensors.count(sc_name) || !tensors.count(am_name) || !tensors.count(dn_name)) {
      std::cerr << "missing scale/amax/denom for " << name << "\n";
      std::fclose(fin);
      return 1;
    }
    float den = 0.0f;
    if (!read_exact(fin, data_base + tensors[dn_name].start, &den, 4)) {
      std::fclose(fin);
      return 1;
    }
    const bool is_nf3 = (std::fabs(den - 448.0f) < 1.0f);
    const int64_t E = ti.shape[0];
    const int64_t N = ti.shape[1];
    const int64_t row_bytes = ti.shape[2];
    const int64_t K = is_nf3 ? (row_bytes * 8 / 3) : (row_bytes * 2);
    const int64_t grp = is_nf3 ? 32 : 16;
    const int64_t ng = K / grp;
    const float* grid_vals = is_nf3 ? kNf3SortedVal : kE2m1SortedVal;
    const int max_grid_idx = is_nf3 ? 7 : 14;

    const size_t code_bytes = static_cast<size_t>(ti.end - ti.start);
    const size_t sc_bytes = static_cast<size_t>(tensors[sc_name].end - tensors[sc_name].start);
    std::vector<uint8_t> codes(code_bytes);
    std::vector<uint8_t> scales_raw(sc_bytes);
    std::vector<float> amax(static_cast<size_t>(E));
    if (!read_exact(fin, data_base + ti.start, codes.data(), code_bytes) ||
        !read_exact(fin, data_base + tensors[sc_name].start, scales_raw.data(), sc_bytes) ||
        !read_exact(fin, data_base + tensors[am_name].start, amax.data(), amax.size() * 4)) {
      std::cerr << "read failed for expert " << name << "\n";
      std::fclose(fin);
      return 1;
    }

    const size_t exp_code_bytes = static_cast<size_t>(N * row_bytes);
    const size_t exp_sc_bytes = static_cast<size_t>(N * ng);

    std::atomic<int64_t> next_e{0};
    std::mutex stat_mu;
    double t_max_sub = 0.0, t_max_frob = 0.0;
    uint64_t t_fails = 0, t_changed = 0, t_total = 0;

    const unsigned tw = std::min<unsigned>(n_threads, static_cast<unsigned>(E));
    std::vector<std::thread> workers;
    for (unsigned t = 0; t < tw; ++t) {
      workers.emplace_back([&]() {
        std::vector<uint8_t> idx0(static_cast<size_t>(N * K));
        std::vector<uint8_t> idx_cur(static_cast<size_t>(N * K));
        std::vector<float> sc_full(static_cast<size_t>(N * K));
        std::vector<float> w0(static_cast<size_t>(N * K));
        std::vector<float> w_req(static_cast<size_t>(N * K));
        // Column buffers for axis=0
        std::vector<uint8_t> col_idx;
        std::vector<float> col_w0, col_sc;
        if (axis == 0) {
          col_idx.resize(static_cast<size_t>(N));
          col_w0.resize(static_cast<size_t>(N));
          col_sc.resize(static_cast<size_t>(N));
        }
        StepScratch scratch;
        scratch.cands.reserve(static_cast<size_t>(plan.d_model));

        while (true) {
          const int64_t e = next_e.fetch_add(1);
          if (e >= E) break;
          uint8_t* ec = codes.data() + static_cast<size_t>(e) * exp_code_bytes;
          const uint8_t* es = scales_raw.data() + static_cast<size_t>(e) * exp_sc_bytes;
          const float outer = round_bf16(amax[static_cast<size_t>(e)]) / round_bf16(den);

          // Decode sorted indices, effective scales, and w0
          if (is_nf3) {
            uint8_t c32[32];
            for (int64_t g = 0; g < N * ng; ++g) {
              const float sq = g_e4m3_lut[es[g]] * outer;
              unpack32_nf3(ec + g * 12, c32);
              const int64_t off = g * 32;
              for (int j = 0; j < 32; ++j) {
                const uint8_t sidx = kNf3CodeToSorted[c32[j]];
                idx0[off + j] = sidx;
                sc_full[off + j] = sq;
                w0[off + j] = grid_vals[sidx] * sq;
              }
            }
          } else {
            for (int64_t g = 0; g < N * ng; ++g) {
              const float sq = g_e4m3_lut[es[g]] * outer;
              const int64_t off = g * 16;
              for (int j = 0; j < 8; ++j) {
                const uint8_t b = ec[g * 8 + j];
                const uint8_t s0 = kE2m1NibToSorted[b & 15u];
                const uint8_t s1 = kE2m1NibToSorted[b >> 4];
                idx0[off + 2 * j + 0] = s0;
                idx0[off + 2 * j + 1] = s1;
                sc_full[off + 2 * j + 0] = sq;
                sc_full[off + 2 * j + 1] = sq;
                w0[off + 2 * j + 0] = grid_vals[s0] * sq;
                w0[off + 2 * j + 1] = grid_vals[s1] * sq;
              }
            }
          }

          GQuantMetrics gm{};
          uint32_t passes = plan.base_passes;
          while (true) {
            idx_cur = idx0;
            if (axis == 1) {
              for (int64_t row = 0; row < N; ++row) {
                const size_t off = static_cast<size_t>(row) * K;
                grid_step_1d(idx_cur.data() + off, w0.data() + off, sc_full.data() + off,
                             static_cast<int>(K), grid_vals, max_grid_idx, dirs,
                             static_cast<int>(passes), scratch);
              }
            } else {
              for (int64_t col = 0; col < K; ++col) {
                for (int64_t row = 0; row < N; ++row) {
                  const size_t idx = static_cast<size_t>(row) * K + col;
                  col_idx[row] = idx_cur[idx];
                  col_w0[row] = w0[idx];
                  col_sc[row] = sc_full[idx];
                }
                grid_step_1d(col_idx.data(), col_w0.data(), col_sc.data(),
                             static_cast<int>(N), grid_vals, max_grid_idx, dirs,
                             static_cast<int>(passes), scratch);
                for (int64_t row = 0; row < N; ++row) {
                  idx_cur[static_cast<size_t>(row) * K + col] = col_idx[row];
                }
              }
            }
            for (size_t i = 0; i < idx_cur.size(); ++i) w_req[i] = grid_vals[idx_cur[i]] * sc_full[i];
            gm = eval_g_quant_expert(w0.data(), w_req.data(), static_cast<int>(N),
                                     static_cast<int>(K), axis, dirs,
                                     plan.max_dir_res, plan.max_rel_frob);
            if (gm.passed || passes >= plan.max_passes) break;
            passes = std::min(plan.max_passes, passes + 2u);
          }

          // Count changed codes & repack into ec (leaving untouched weights bit-identical!)
          uint64_t changed = 0;
          for (size_t i = 0; i < idx_cur.size(); ++i) {
            if (idx_cur[i] != idx0[i]) ++changed;
          }
          if (is_nf3) {
            uint8_t c32[32];
            for (int64_t g = 0; g < N * ng; ++g) {
              const int64_t off = g * 32;
              for (int j = 0; j < 32; ++j) c32[j] = kNf3SortedToCode[idx_cur[off + j]];
              pack32_nf3(c32, ec + g * 12);
            }
          } else {
            for (int64_t g = 0; g < N * ng; ++g) {
              const int64_t off = g * 16;
              for (int j = 0; j < 8; ++j) {
                const uint8_t c0 = kE2m1SortedToNib[idx_cur[off + 2 * j + 0]];
                const uint8_t c1 = kE2m1SortedToNib[idx_cur[off + 2 * j + 1]];
                ec[g * 8 + j] = static_cast<uint8_t>((c0 & 15u) | ((c1 & 15u) << 4));
              }
            }
          }

          std::lock_guard<std::mutex> lk(stat_mu);
          if (gm.sub_res > t_max_sub) t_max_sub = gm.sub_res;
          if (gm.rel_frob > t_max_frob) t_max_frob = gm.rel_frob;
          if (!gm.passed) ++t_fails;
          t_changed += changed;
          t_total += idx_cur.size();
        }
      });
    }
    for (auto& w : workers) w.join();

    const double pct_unchanged = 100.0 * (1.0 - static_cast<double>(t_changed) / std::max<uint64_t>(1, t_total));
    std::cout << "  [" << (is_nf3 ? "NF3_G32" : "NVFP4") << "] " << name
              << " axis=" << axis << " dirs=" << dirs.size()
              << " | max_sub_res=" << std::fixed << std::setprecision(5) << t_max_sub
              << " max_rel_frob=" << t_max_frob
              << " unchanged=" << std::setprecision(2) << pct_unchanged << "%"
              << " fails=" << t_fails << "\n";
    worst_sub_res = std::max(worst_sub_res, t_max_sub);
    worst_rel_frob = std::max(worst_rel_frob, t_max_frob);
    total_gquant_fails += t_fails;
    total_changed += t_changed;
    total_codes += t_total;
    edited_bytes[name] = std::move(codes);
  }

  // If no tensors in this shard were modified, exit with code 0 and print UNTOUCHED (caller hardlinks).
  if (edited_tensor_count == 0) {
    std::fclose(fin);
    std::cout << "[shard] UNTOUCHED (0 edited tensors): " << in_path << "\n";
    return 0;
  }

  if (total_gquant_fails > 0) {
    std::fclose(fin);
    std::cerr << "[G-QUANT FAIL] " << total_gquant_fails << " experts exceeded gate (max_sub_res="
              << worst_sub_res << ", max_rel_frob=" << worst_rel_frob << ")\n";
    return 3;
  }

  // Write exact same safetensors layout (header keys + __metadata__ + byte lengths preserved verbatim!)
  // Atomic .tmp -> rename.
  const std::string tmp_path = out_path + ".tmp";
  FILE* fout = std::fopen(tmp_path.c_str(), "wb");
  if (!fout) { std::perror(tmp_path.c_str()); std::fclose(fin); return 1; }

  // Header bytes are identical because every tensor keeps its exact byte length and dtype!
  if (!write_exact(fout, &hlen, 8) || !write_exact(fout, hjson.data(), hlen)) {
    std::cerr << "failed writing header\n";
    std::fclose(fin);
    std::fclose(fout);
    return 1;
  }

  // Sort tensors by original start offset to stream linearly without seeking output.
  std::vector<const TensorInfo*> by_off;
  by_off.reserve(key_order.size());
  for (const auto& k : key_order) by_off.push_back(&tensors[k]);
  std::sort(by_off.begin(), by_off.end(),
            [](const TensorInfo* a, const TensorInfo* b) { return a->start < b->start; });

  std::vector<uint8_t> copy_buf(16ull << 20);
  uint64_t cur_off = 0;
  for (const TensorInfo* ti : by_off) {
    if (ti->start != cur_off) {
      std::cerr << "non-contiguous offset at " << ti->name << "\n";
      std::fclose(fin);
      std::fclose(fout);
      return 1;
    }
    const uint64_t nb = ti->end - ti->start;
    auto it = edited_bytes.find(ti->name);
    if (it != edited_bytes.end()) {
      if (it->second.size() != nb || !write_exact(fout, it->second.data(), nb)) {
        std::cerr << "write edited failed: " << ti->name << "\n";
        std::fclose(fin);
        std::fclose(fout);
        return 1;
      }
      it->second.clear();
      it->second.shrink_to_fit();
    } else {
      if (::fseeko(fin, static_cast<off_t>(data_base + ti->start), SEEK_SET) != 0) {
        std::fclose(fin); std::fclose(fout); return 1;
      }
      uint64_t rem = nb;
      while (rem > 0) {
        const size_t chunk = static_cast<size_t>(std::min<uint64_t>(rem, copy_buf.size()));
        if (std::fread(copy_buf.data(), 1, chunk, fin) != chunk ||
            !write_exact(fout, copy_buf.data(), chunk)) {
          std::cerr << "passthrough copy failed: " << ti->name << "\n";
          std::fclose(fin); std::fclose(fout); return 1;
        }
        rem -= chunk;
      }
    }
    cur_off += nb;
  }

  std::fclose(fin);
  if (std::fclose(fout) != 0 || std::rename(tmp_path.c_str(), out_path.c_str()) != 0) {
    std::perror("atomic rename failed");
    return 1;
  }

  const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  const double pct_unch = total_codes ? (100.0 * (1.0 - static_cast<double>(total_changed) / total_codes)) : 100.0;
  std::cout << "[shard] OK " << out_path << " (" << edited_tensor_count << " edited, "
            << std::fixed << std::setprecision(1) << dt << "s | worst_sub_res="
            << std::setprecision(5) << worst_sub_res << " worst_rel_frob=" << worst_rel_frob
            << " unchanged=" << std::setprecision(2) << pct_unch << "%)\n";
  return 0;
}
