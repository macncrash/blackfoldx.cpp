// Blackfold Lossless Native Abliteration Engine for GLM-5.3-Flash-EXL3-TR3-4bpw
//
// GLM-5.3-Flash-EXL3-TR3-4bpw keeps ALL non-routed weights in official native BF16
// ("scope": "glm53_routed_experts_only", "non_routed_dtype_policy": "official_source_native"):
//   - All 46 layers' Attention o_proj (34 KDA + 12 MLA) & input projections: BF16
//   - All 43 MoE layers' Shared Experts (down/gate/up) & Router (mlp.gate): BF16
//   - All 3 Dense layers (layers.0..2 down/gate/up): BF16
//   - lm_head.weight: BF16 (with Control-Boundary Lexotomy: id <= 2 || id >= 154816 untouched)
//   - All 37,152 EXL3 routed expert tensors + all vision encoder weights: 100.00% BIT-IDENTICAL
//
// Build:
//   g++ -O3 -ffp-contract=off -std=c++17 -pthread tools/abliterate_glm5_native.cpp -o abliterate_glm5_native

#include <dirent.h>
#include <sys/stat.h>
#include <unistd.h>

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
#include <string>
#include <thread>
#include <vector>

namespace {

inline float bf16_to_float(uint16_t h) {
  uint32_t u = static_cast<uint32_t>(h) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, 4);
  return f;
}

inline uint16_t float_to_bf16(float x) {
  uint32_t u = 0;
  std::memcpy(&u, &x, 4);
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
  const uint32_t lsb = (u >> 16) & 1u;
  u += 0x7FFFu + lsb;
  return static_cast<uint16_t>(u >> 16);
}

struct DirSpec {
  float strength = 1.0f;
  std::vector<float> u;
};

struct AblationPlan {
  uint32_t num_layers = 0;
  uint32_t d_model = 0;
  uint32_t lex_lo_max = 2;
  uint32_t lex_hi_start = 154816;
  float max_rel_frob = 0.25f;
  std::vector<std::vector<DirSpec>> layer_dirs;
  std::vector<DirSpec> head_dirs;
};

bool load_plan(const std::string& path, AblationPlan& plan, std::string& err) {
  std::ifstream f(path, std::ios::binary);
  if (!f) { err = "cannot open plan: " + path; return false; }
  char magic[8]{};
  f.read(magic, 8);
  if (std::memcmp(magic, "DSAB0001", 8) != 0) { err = "bad plan magic"; return false; }
  uint32_t dm = 0, nl = 0, lex_lo = 2, lex_hi = 154816, bp = 0, mp = 0;
  float mdr = 0.05f, mrf = 0.15f;
  f.read(reinterpret_cast<char*>(&dm), 4);
  f.read(reinterpret_cast<char*>(&nl), 4);
  f.read(reinterpret_cast<char*>(&lex_lo), 4);
  f.read(reinterpret_cast<char*>(&lex_hi), 4);
  f.read(reinterpret_cast<char*>(&mdr), 4);
  f.read(reinterpret_cast<char*>(&mrf), 4);
  f.read(reinterpret_cast<char*>(&bp), 4);
  f.read(reinterpret_cast<char*>(&mp), 4);
  if (!f) { err = "truncated plan header"; return false; }

  plan.num_layers = nl;
  plan.d_model = dm;
  plan.lex_lo_max = lex_lo;
  plan.lex_hi_start = lex_hi;
  plan.layer_dirs.assign(nl, {});
  plan.head_dirs.clear();

  auto read_dirs = [&](std::vector<DirSpec>& dst) -> bool {
    uint32_t n_dirs = 0;
    f.read(reinterpret_cast<char*>(&n_dirs), 4);
    if (!f) { err = "truncated plan dir count"; return false; }
    dst.resize(n_dirs);
    for (uint32_t j = 0; j < n_dirs; ++j) {
      f.read(reinterpret_cast<char*>(&dst[j].strength), 4);
      dst[j].u.resize(dm);
      f.read(reinterpret_cast<char*>(dst[j].u.data()), static_cast<std::streamsize>(dm * 4));
      if (!f) { err = "truncated plan vector"; return false; }
      double n2 = 0.0;
      for (float v : dst[j].u) n2 += static_cast<double>(v) * v;
      if (n2 > 0.0) {
        const float inv = static_cast<float>(1.0 / std::sqrt(n2));
        for (float& v : dst[j].u) v *= inv;
      }
    }
    return true;
  };
  for (uint32_t l = 0; l < nl; ++l) {
    if (!read_dirs(plan.layer_dirs[l])) return false;
  }
  if (!read_dirs(plan.head_dirs)) return false;
  return true;
}

struct TensorInfo {
  std::string name;
  std::string dtype;
  std::vector<int64_t> shape;
  uint64_t start = 0;
  uint64_t end = 0;
};

void skip_ws(const std::string& s, size_t& i) {
  while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) ++i;
}

bool parse_json_str(const std::string& s, size_t& i, std::string& out) {
  skip_ws(s, i);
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
    } else out.push_back(c);
  }
  return false;
}

bool parse_json_int(const std::string& s, size_t& i, int64_t& out) {
  skip_ws(s, i);
  bool neg = false;
  if (i < s.size() && s[i] == '-') { neg = true; ++i; }
  if (i >= s.size() || s[i] < '0' || s[i] > '9') return false;
  int64_t v = 0;
  while (i < s.size() && s[i] >= '0' && s[i] <= '9') { v = v * 10 + (s[i] - '0'); ++i; }
  out = neg ? -v : v;
  return true;
}

bool skip_json_val(const std::string& s, size_t& i) {
  skip_ws(s, i);
  if (i >= s.size()) return false;
  if (s[i] == '"') { std::string tmp; return parse_json_str(s, i, tmp); }
  if (s[i] == '{') {
    ++i;
    skip_ws(s, i);
    if (i < s.size() && s[i] == '}') { ++i; return true; }
    while (i < s.size()) {
      std::string k;
      if (!parse_json_str(s, i, k)) return false;
      skip_ws(s, i); if (i >= s.size() || s[i] != ':') return false; ++i;
      if (!skip_json_val(s, i)) return false;
      skip_ws(s, i);
      if (i < s.size() && s[i] == ',') { ++i; continue; }
      if (i < s.size() && s[i] == '}') { ++i; return true; }
      return false;
    }
    return false;
  }
  if (s[i] == '[') {
    ++i;
    skip_ws(s, i);
    if (i < s.size() && s[i] == ']') { ++i; return true; }
    while (i < s.size()) {
      if (!skip_json_val(s, i)) return false;
      skip_ws(s, i);
      if (i < s.size() && s[i] == ',') { ++i; continue; }
      if (i < s.size() && s[i] == ']') { ++i; return true; }
      return false;
    }
    return false;
  }
  while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']' && s[i] != ' ' && s[i] != '\n' && s[i] != '\r') ++i;
  return true;
}

bool parse_safetensors_header(const std::string& hdr, std::vector<std::string>& key_order,
                              std::map<std::string, TensorInfo>& out, std::string& err) {
  size_t i = 0;
  skip_ws(hdr, i);
  if (i >= hdr.size() || hdr[i] != '{') { err = "header not object"; return false; }
  ++i;
  while (i < hdr.size()) {
    skip_ws(hdr, i);
    if (i < hdr.size() && hdr[i] == '}') break;
    std::string k;
    if (!parse_json_str(hdr, i, k)) { err = "bad header key"; return false; }
    skip_ws(hdr, i); if (i >= hdr.size() || hdr[i] != ':') { err = "expected :"; return false; } ++i;
    if (k == "__metadata__") {
      if (!skip_json_val(hdr, i)) { err = "bad __metadata__"; return false; }
    } else {
      skip_ws(hdr, i); if (i >= hdr.size() || hdr[i] != '{') { err = "expected tensor obj"; return false; } ++i;
      TensorInfo ti;
      ti.name = k;
      while (i < hdr.size()) {
        skip_ws(hdr, i);
        if (i < hdr.size() && hdr[i] == '}') { ++i; break; }
        std::string fk;
        if (!parse_json_str(hdr, i, fk)) { err = "bad field key"; return false; }
        skip_ws(hdr, i); if (i >= hdr.size() || hdr[i] != ':') { err = "expected :"; return false; } ++i;
        if (fk == "dtype") {
          if (!parse_json_str(hdr, i, ti.dtype)) return false;
        } else if (fk == "shape") {
          skip_ws(hdr, i); if (i >= hdr.size() || hdr[i] != '[') return false; ++i;
          skip_ws(hdr, i);
          if (i < hdr.size() && hdr[i] == ']') { ++i; }
          else {
            while (i < hdr.size()) {
              int64_t v = 0; if (!parse_json_int(hdr, i, v)) return false;
              ti.shape.push_back(v);
              skip_ws(hdr, i);
              if (i < hdr.size() && hdr[i] == ',') { ++i; continue; }
              if (i < hdr.size() && hdr[i] == ']') { ++i; break; }
              return false;
            }
          }
        } else if (fk == "data_offsets") {
          skip_ws(hdr, i); if (i >= hdr.size() || hdr[i] != '[') return false; ++i;
          int64_t a = 0, b = 0;
          if (!parse_json_int(hdr, i, a)) return false;
          skip_ws(hdr, i); if (i >= hdr.size() || hdr[i] != ',') return false; ++i;
          if (!parse_json_int(hdr, i, b)) return false;
          skip_ws(hdr, i); if (i >= hdr.size() || hdr[i] != ']') return false; ++i;
          ti.start = static_cast<uint64_t>(a);
          ti.end = static_cast<uint64_t>(b);
        } else {
          if (!skip_json_val(hdr, i)) return false;
        }
        skip_ws(hdr, i);
        if (i < hdr.size() && hdr[i] == ',') { ++i; continue; }
      }
      key_order.push_back(k);
      out[k] = std::move(ti);
    }
    skip_ws(hdr, i);
    if (i < hdr.size() && hdr[i] == ',') { ++i; continue; }
    if (i < hdr.size() && hdr[i] == '}') { ++i; break; }
  }
  return true;
}

bool write_exact(FILE* f, const void* buf, size_t n) {
  const auto* p = static_cast<const uint8_t*>(buf);
  while (n > 0) {
    size_t w = std::fwrite(p, 1, n, f);
    if (w == 0) return false;
    p += w;
    n -= w;
  }
  return true;
}

// Classify GLM-5.3-Flash native BF16 tensors touching the residual stream D=4096.
// axis=0: residual writers [D, K] (rows projected)
// axis=1: residual readers [N, D] (columns projected)
bool classify_glm5_tensor(const TensorInfo& ti, uint32_t d_model, int& layer_out, int& axis_out) {
  if (ti.dtype != "BF16" || ti.shape.size() != 2) return false;
  const std::string& name = ti.name;
  if (name == "lm_head.weight") {
    if (ti.shape[1] != d_model) return false;
    layer_out = -1;
    axis_out = 1;
    return true;
  }
  const std::string pfx = "model.language_model.layers.";
  if (name.compare(0, pfx.size(), pfx) != 0) return false;
  size_t dot = name.find('.', pfx.size());
  if (dot == std::string::npos) return false;
  int l = std::atoi(name.substr(pfx.size(), dot - pfx.size()).c_str());
  const std::string rest = name.substr(dot + 1);
  layer_out = l;

  // Residual writers [D, K] -> axis 0
  if (rest == "self_attn.o_proj.weight" ||
      rest == "mlp.shared_experts.down_proj.weight" ||
      rest == "mlp.down_proj.weight") {
    if (ti.shape[0] != d_model) return false;
    axis_out = 0;
    return true;
  }
  // Residual readers [N, D] -> axis 1
  if (rest == "self_attn.q_proj.weight" ||
      rest == "self_attn.k_proj.weight" ||
      rest == "self_attn.v_proj.weight" ||
      rest == "self_attn.b_proj.weight" ||
      rest == "self_attn.f_a_proj.weight" ||
      rest == "self_attn.g_a_proj.weight" ||
      rest == "self_attn.q_a_proj.weight" ||
      rest == "self_attn.kv_a_proj_with_mqa.weight" ||
      rest == "self_attn.indexer.wk.weight" ||
      rest == "self_attn.indexer.weights_proj.weight" ||
      rest == "self_attn.indexer.index_kpool_compress_gate" ||
      rest == "mlp.shared_experts.gate_proj.weight" ||
      rest == "mlp.shared_experts.up_proj.weight" ||
      rest == "mlp.gate_proj.weight" ||
      rest == "mlp.up_proj.weight" ||
      rest == "mlp.gate.weight") {
    if (ti.shape[1] != d_model) return false;
    axis_out = 1;
    return true;
  }
  return false;
}

int process_shard(const std::string& in_path, const std::string& out_path,
                  const AblationPlan& plan, unsigned n_threads,
                  uint64_t& edited_cnt_out, double& worst_frob_out) {
  edited_cnt_out = 0;
  worst_frob_out = 0.0;
  FILE* fin = std::fopen(in_path.c_str(), "rb");
  if (!fin) { std::perror(in_path.c_str()); return 1; }
  uint64_t hlen = 0;
  if (std::fread(&hlen, 8, 1, fin) != 1 || hlen == 0 || hlen > (64ull << 20)) {
    std::fclose(fin); return 1;
  }
  std::string hjson(hlen, '\0');
  if (std::fread(&hjson[0], 1, hlen, fin) != hlen) { std::fclose(fin); return 1; }
  const uint64_t data_base = 8ull + hlen;

  std::vector<std::string> key_order;
  std::map<std::string, TensorInfo> tensors;
  std::string err;
  if (!parse_safetensors_header(hjson, key_order, tensors, err)) {
    std::cerr << "header parse error (" << in_path << "): " << err << "\n";
    std::fclose(fin); return 1;
  }

  struct Work {
    const TensorInfo* ti;
    int layer;
    int axis;
    const std::vector<DirSpec>* dirs;
    std::vector<uint8_t> data;
  };
  std::vector<Work> works;
  for (const auto& k : key_order) {
    const auto& ti = tensors[k];
    int l = -1, ax = -1;
    if (!classify_glm5_tensor(ti, plan.d_model, l, ax)) continue;
    const std::vector<DirSpec>* dp =
        (l < 0) ? &plan.head_dirs
                : (static_cast<uint32_t>(l) < plan.num_layers ? &plan.layer_dirs[l] : nullptr);
    if (!dp || dp->empty()) continue;
    works.push_back({&ti, l, ax, dp, {}});
  }

  if (works.empty()) {
    std::fclose(fin);
    ::unlink(out_path.c_str());
    if (::link(in_path.c_str(), out_path.c_str()) != 0) {
      // Fallback symlink if cross-filesystem
      if (::symlink(in_path.c_str(), out_path.c_str()) != 0) {
        std::perror("link/symlink untouched shard failed");
        return 1;
      }
    }
    return 0;
  }

  for (auto& w : works) {
    const uint64_t nb = w.ti->end - w.ti->start;
    w.data.resize(nb);
    if (::fseeko(fin, static_cast<off_t>(data_base + w.ti->start), SEEK_SET) != 0 ||
        std::fread(w.data.data(), 1, nb, fin) != nb) {
      std::fclose(fin); return 1;
    }
  }

  std::atomic<size_t> next_idx{0};
  std::mutex mu;
  double worst_frob = 0.0;
  const unsigned nt = std::min<unsigned>(n_threads, static_cast<unsigned>(works.size()));
  std::vector<std::thread> pool;
  for (unsigned t = 0; t < nt; ++t) {
    pool.emplace_back([&]() {
      while (true) {
        const size_t wi = next_idx.fetch_add(1);
        if (wi >= works.size()) break;
        auto& w = works[wi];
        const int64_t N = w.ti->shape[0];
        const int64_t K = w.ti->shape[1];
        auto* p = reinterpret_cast<uint16_t*>(w.data.data());
        const auto& dirs = *w.dirs;
        const bool is_head = (w.layer < 0);
        double norm0_sq = 0.0, diff_sq = 0.0;
        std::vector<double> dots(dirs.size());

        if (w.axis == 1) {
          for (int64_t r = 0; r < N; ++r) {
            if (is_head && (static_cast<uint64_t>(r) <= plan.lex_lo_max ||
                            static_cast<uint64_t>(r) >= plan.lex_hi_start)) {
              continue;
            }
            uint16_t* row = p + static_cast<size_t>(r) * K;
            for (size_t j = 0; j < dirs.size(); ++j) {
              double d = 0.0;
              const float* u = dirs[j].u.data();
              for (int64_t c = 0; c < K; ++c) d += static_cast<double>(bf16_to_float(row[c])) * u[c];
              dots[j] = d * dirs[j].strength;
            }
            for (int64_t c = 0; c < K; ++c) {
              const double v0 = bf16_to_float(row[c]);
              double v = v0;
              for (size_t j = 0; j < dirs.size(); ++j) v -= dots[j] * dirs[j].u[c];
              const uint16_t b1 = float_to_bf16(static_cast<float>(v));
              const double v1 = bf16_to_float(b1);
              row[c] = b1;
              norm0_sq += v0 * v0;
              const double df = v1 - v0;
              diff_sq += df * df;
            }
          }
        } else {
          // axis == 0: project each column [N] along dirs
          for (int64_t c = 0; c < K; ++c) {
            for (size_t j = 0; j < dirs.size(); ++j) {
              double d = 0.0;
              const float* u = dirs[j].u.data();
              for (int64_t r = 0; r < N; ++r) {
                d += static_cast<double>(bf16_to_float(p[static_cast<size_t>(r) * K + c])) * u[r];
              }
              dots[j] = d * dirs[j].strength;
            }
            for (int64_t r = 0; r < N; ++r) {
              const size_t idx = static_cast<size_t>(r) * K + c;
              const double v0 = bf16_to_float(p[idx]);
              double v = v0;
              for (size_t j = 0; j < dirs.size(); ++j) v -= dots[j] * dirs[j].u[r];
              const uint16_t b1 = float_to_bf16(static_cast<float>(v));
              const double v1 = bf16_to_float(b1);
              p[idx] = b1;
              norm0_sq += v0 * v0;
              const double df = v1 - v0;
              diff_sq += df * df;
            }
          }
        }
        const double rel_frob = (norm0_sq > 0.0) ? std::sqrt(diff_sq / norm0_sq) : 0.0;
        std::lock_guard<std::mutex> lk(mu);
        worst_frob = std::max(worst_frob, rel_frob);
      }
    });
  }
  for (auto& th : pool) th.join();

  std::map<std::string, std::vector<uint8_t>*> emap;
  for (auto& w : works) emap[w.ti->name] = &w.data;

  const std::string tmp_path = out_path + ".tmp";
  FILE* fout = std::fopen(tmp_path.c_str(), "wb");
  if (!fout) { std::perror(tmp_path.c_str()); std::fclose(fin); return 1; }
  if (!write_exact(fout, &hlen, 8) || !write_exact(fout, hjson.data(), hlen)) {
    std::fclose(fin); std::fclose(fout); return 1;
  }

  std::vector<const TensorInfo*> by_off;
  by_off.reserve(key_order.size());
  for (const auto& k : key_order) by_off.push_back(&tensors[k]);
  std::sort(by_off.begin(), by_off.end(),
            [](const TensorInfo* a, const TensorInfo* b) { return a->start < b->start; });

  std::vector<uint8_t> cbuf(16ull << 20);
  for (const TensorInfo* ti : by_off) {
    const uint64_t nb = ti->end - ti->start;
    auto it = emap.find(ti->name);
    if (it != emap.end()) {
      if (it->second->size() != nb || !write_exact(fout, it->second->data(), nb)) {
        std::fclose(fin); std::fclose(fout); return 1;
      }
    } else {
      if (::fseeko(fin, static_cast<off_t>(data_base + ti->start), SEEK_SET) != 0) {
        std::fclose(fin); std::fclose(fout); return 1;
      }
      uint64_t rem = nb;
      while (rem > 0) {
        const size_t ch = static_cast<size_t>(std::min<uint64_t>(rem, cbuf.size()));
        if (std::fread(cbuf.data(), 1, ch, fin) != ch || !write_exact(fout, cbuf.data(), ch)) {
          std::fclose(fin); std::fclose(fout); return 1;
        }
        rem -= ch;
      }
    }
  }
  std::fclose(fin);
  if (std::fclose(fout) != 0 || std::rename(tmp_path.c_str(), out_path.c_str()) != 0) {
    std::perror("atomic rename failed"); return 1;
  }
  edited_cnt_out = works.size();
  worst_frob_out = worst_frob;
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  std::string dir_in, dir_out, plan_path;
  unsigned n_threads = std::max(1u, std::thread::hardware_concurrency());
  uint32_t lex_hi_override = 0;

  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--dir-in" && i + 1 < argc) dir_in = argv[++i];
    else if (a == "--dir-out" && i + 1 < argc) dir_out = argv[++i];
    else if (a == "--plan" && i + 1 < argc) plan_path = argv[++i];
    else if (a == "--threads" && i + 1 < argc) n_threads = std::max(1, std::atoi(argv[++i]));
    else if (a == "--lex-hi" && i + 1 < argc) lex_hi_override = static_cast<uint32_t>(std::atoi(argv[++i]));
  }
  if (dir_in.empty() || dir_out.empty() || plan_path.empty()) {
    std::cerr << "usage: abliterate_glm5_native --dir-in SRC --dir-out DST --plan PLAN.bin [--threads 16] [--lex-hi 154816]\n";
    return 2;
  }

  AblationPlan plan;
  std::string err;
  if (!load_plan(plan_path, plan, err)) { std::cerr << err << "\n"; return 1; }
  if (lex_hi_override > 0) plan.lex_hi_start = lex_hi_override;
  if (plan.lex_hi_start < 150000) plan.lex_hi_start = 154816;  // Protect GLM-5.3 control tokens [154816..154879]

  ::mkdir(dir_out.c_str(), 0755);
  DIR* dp = ::opendir(dir_in.c_str());
  if (!dp) { std::perror(dir_in.c_str()); return 1; }
  std::vector<std::string> shards, others;
  while (dirent* de = ::readdir(dp)) {
    std::string fn = de->d_name;
    if (fn == "." || fn == "..") continue;
    if (fn.size() > 12 && fn.compare(fn.size() - 12, 12, ".safetensors") == 0) shards.push_back(fn);
    else others.push_back(fn);
  }
  ::closedir(dp);
  std::sort(shards.begin(), shards.end());
  std::sort(others.begin(), others.end());

  // Hardlink or copy non-safetensors metadata files
  for (const auto& fn : others) {
    const std::string src = dir_in + "/" + fn;
    const std::string dst = dir_out + "/" + fn;
    struct stat st{};
    if (::stat(src.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) continue;
    ::unlink(dst.c_str());
    if (::link(src.c_str(), dst.c_str()) != 0) {
      std::ifstream fi(src, std::ios::binary);
      std::ofstream fo(dst, std::ios::binary | std::ios::trunc);
      fo << fi.rdbuf();
    }
  }

  const auto t0 = std::chrono::steady_clock::now();
  uint64_t total_edited = 0, edited_shards = 0, linked_shards = 0;
  double worst_frob = 0.0;
  for (const auto& fn : shards) {
    uint64_t ec = 0;
    double wf = 0.0;
    if (process_shard(dir_in + "/" + fn, dir_out + "/" + fn, plan, n_threads, ec, wf) != 0) {
      return 1;
    }
    if (ec > 0) {
      ++edited_shards;
      total_edited += ec;
      worst_frob = std::max(worst_frob, wf);
    } else {
      ++linked_shards;
    }
  }
  const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::cout << "[glm5-ablit] OK " << dir_out << " (" << edited_shards << " edited shards / "
            << linked_shards << " hardlinked EXL3-only shards | " << total_edited
            << " BF16 tensors edited, 100% EXL3 bit-identical | worst_rel_frob="
            << std::fixed << std::setprecision(5) << worst_frob << " | lex_hi=" << plan.lex_hi_start
            << " | " << std::setprecision(1) << dt << "s)\n";
  return 0;
}
