#include "blackfold/dsv41_exl3.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>

#ifdef BLACKFOLD_HAS_CUDA
#include <cuda.h>
#include <cuda_runtime.h>
#endif

namespace bf::dsv41 {

std::pair<uint32_t, uint32_t> Dsv41Exl3Kernels::linear_plan(size_t k, size_t n) {
  constexpr size_t kBlocks = 192;
  constexpr size_t kMinTiles = 8;
  const size_t kt = k / 16;
  const size_t nb = n / 128;
  size_t sk = 1;
  size_t wk = (nb >= 64) ? 8 : 4;
  if (nb < 64) {
    while (nb * sk < kBlocks && sk < 64) sk *= 2;
  }
  while ((wk > 4 || sk > 1) && ((kt % (sk * wk)) != 0 || kt / (sk * wk) < kMinTiles)) {
    if (wk > 4) wk = 4;
    else if (sk > 1) sk /= 2;
    else break;
  }
  return {static_cast<uint32_t>(sk), static_cast<uint32_t>(wk)};
}

size_t Dsv41Exl3Kernels::linear_z_floats(const std::vector<Dsv41Linear>& layers, size_t m) {
  size_t n = 0;
  for (const auto& l : layers) {
    size_t pn = (l.plan_n != 0) ? l.plan_n : l.n;
    auto [sk, wk] = linear_plan(l.k, pn);
    (void)wk;
    if (sk > 1) n += static_cast<size_t>(sk) * m * l.n;
  }
  return n;
}

#ifdef BLACKFOLD_HAS_CUDA
namespace {

constexpr uint32_t kCodebookMul1 = 2;
constexpr int kGMax = 8;
constexpr int kDecodeStages = 3;

struct GLayer {
  uint64_t xh = 0;
  uint64_t T = 0;
  uint64_t svh = 0;
  uint64_t bias = 0;
  uint64_t y = 0;
  uint64_t Z = 0;
  uint64_t counters = 0;
  int64_t ldx = 0;
  int64_t ldy = 0;
  int64_t stride_k = 0;
  int64_t stride_nb = 0;
  int32_t y_dtype = 0;
  int32_t K = 0;
  int32_t N = 0;
  int32_t SK = 0;
  int32_t first = 0;
  uint64_t rsuh = 0;
  uint64_t rxh = 0;
  int64_t ldr = 0;
  int32_t roff = 0;
  uint64_t rcos = 0;
  uint64_t rsin = 0;
  uint64_t rpos = 0;
  int32_t rhd = 0;
  int32_t rrd = 0;
};
static_assert(sizeof(GLayer) == 176, "GLayer ABI mismatch");

struct GArgs {
  GLayer l[kGMax];
  int32_t n = 0;
  int32_t M = 0;
  int32_t discard = 0;
};
static_assert(sizeof(GArgs) == 1424, "GArgs ABI mismatch");

struct RLayer {
  uint64_t x = 0;
  uint64_t suh = 0;
  uint64_t xh = 0;
  int64_t ldx = 0;
  int32_t x_dtype = 0;
  int32_t K = 0;
  int32_t first = 0;
};
static_assert(sizeof(RLayer) == 48, "RLayer ABI mismatch");

struct RArgs {
  RLayer l[kGMax];
  int32_t n = 0;
  int32_t M = 0;
};
static_assert(sizeof(RArgs) == 392, "RArgs ABI mismatch");

struct DecodeEpi {
  uint64_t pick = 0;
  int32_t E = 0;
  int32_t pad0 = 0;
  uint64_t svh_g = 0;
  uint64_t svh_u = 0;
  uint64_t suh_d = 0;
  uint64_t xd = 0;
  float limit = 0.0f;
  int32_t act_mode = 1;
  uint64_t svh_d = 0;
  uint64_t y = 0;
  uint64_t wts = 0;
  uint64_t add = 0;
  uint64_t out = 0;
  int32_t store_y = 1;
  int32_t pad1 = 0;
  uint64_t cnt = 0;
  uint64_t ready = 0;
  uint64_t ready_cnt = 0;
  uint64_t epoch = 0;
  int32_t discard = 0;
  int32_t pad2 = 0;
};
static_assert(sizeof(DecodeEpi) == 144, "DecodeEpi ABI mismatch");

uint16_t rd16(const uint8_t* p) {
  uint16_t v;
  std::memcpy(&v, p, 2);
  return v;
}
uint32_t rd32(const uint8_t* p) {
  uint32_t v;
  std::memcpy(&v, p, 4);
  return v;
}
uint64_t rd64(const uint8_t* p) {
  uint64_t v;
  std::memcpy(&v, p, 8);
  return v;
}

bool scan_elf_func_symbols(const std::vector<uint8_t>& bytes, std::vector<std::string>& out) {
  if (bytes.size() < 64 || std::memcmp(bytes.data(), "\x7f" "ELF", 4) != 0 || bytes[4] != 2 ||
      bytes[5] != 1)
    return false;
  const uint64_t shoff = rd64(bytes.data() + 0x28);
  const uint16_t shentsize = rd16(bytes.data() + 0x3a);
  const uint16_t shnum = rd16(bytes.data() + 0x3c);
  for (uint16_t i = 0; i < shnum; ++i) {
    const uint64_t h = shoff + static_cast<uint64_t>(i) * shentsize;
    if (h + 64 > bytes.size()) return false;
    if (rd32(bytes.data() + h + 4) != 2) continue;  // SHT_SYMTAB
    const uint64_t off = rd64(bytes.data() + h + 24);
    const uint64_t sz = rd64(bytes.data() + h + 32);
    const uint32_t link = rd32(bytes.data() + h + 40);
    const uint64_t ent = rd64(bytes.data() + h + 56);
    const uint64_t sh = shoff + static_cast<uint64_t>(link) * shentsize;
    if (sh + 64 > bytes.size() || ent == 0) return false;
    const uint64_t strtab = rd64(bytes.data() + sh + 24);
    for (uint64_t sym = off; sym + ent <= off + sz && sym + 24 <= bytes.size(); sym += ent) {
      if ((bytes[sym + 4] & 0x0Fu) != 2u) continue;  // STT_FUNC
      const uint64_t at = strtab + rd32(bytes.data() + sym);
      if (at >= bytes.size()) continue;
      size_t end = static_cast<size_t>(at);
      while (end < bytes.size() && bytes[end] != 0) ++end;
      out.emplace_back(reinterpret_cast<const char*>(bytes.data() + at), end - at);
    }
    return true;
  }
  return false;
}

bool parse_template_args(std::string_view s, int64_t* out, size_t count) {
  if (s.empty() || s[0] != 'I') return false;
  size_t i = 1;
  size_t n = 0;
  while (i < s.size() && s[i] == 'L') {
    if (i + 2 >= s.size()) return false;
    char kind = s[i + 1];
    size_t e = s.find('E', i + 2);
    if (e == std::string_view::npos || n == count) return false;
    if (kind != 'i' && kind != 'b') return false;
    std::string num(s.substr(i + 2, e - (i + 2)));
    out[n++] = std::strtoll(num.c_str(), nullptr, 10);
    i = e + 1;
  }
  return n == count && i < s.size() && s[i] == 'E';
}

bool read_file_bytes(const std::string& path, std::vector<uint8_t>& out, std::string& err) {
  std::ifstream f(path, std::ios::binary);
  if (!f) {
    err = "cannot open cubin: " + path;
    return false;
  }
  out.assign((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  return !out.empty();
}

std::pair<int64_t, int64_t> linear_strides(const Dsv41Linear& l) {
  const int64_t tw = 4 * static_cast<int64_t>(l.k2);
  return {8 * tw, static_cast<int64_t>(l.k / 16) * 8 * tw};
}

size_t expert_range(uint32_t lo, uint32_t hi) {
  if (lo == 8 && hi == 8) return 0;
  if (lo >= 2 && hi <= 10) return 1;
  return 2;
}

bool expert_config(size_t k, size_t n, bool gateup, size_t out[4]) {
  const size_t cands[5][4] = {
      {8, 4, gateup ? 4u : 1u, 1}, {8, 4, 2, 1}, {8, 4, 1, 1}, {4, 4, 2, 2}, {4, 4, 1, 2}};
  for (const auto& c : cands) {
    if ((k % (16 * c[2] * c[1])) == 0 && (n % (16 * c[0])) == 0) {
      std::memcpy(out, c, sizeof(c));
      return true;
    }
  }
  return false;
}

bool cu_launch(CUfunction f, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t bx, uint32_t smem,
               bool pdl, Stream stream, void** params, const char* what, std::string& err) {
  CUlaunchConfig cfg{};
  cfg.gridDimX = gx;
  cfg.gridDimY = gy;
  cfg.gridDimZ = gz;
  cfg.blockDimX = bx;
  cfg.blockDimY = 1;
  cfg.blockDimZ = 1;
  cfg.sharedMemBytes = smem;
  cfg.hStream = reinterpret_cast<CUstream>(stream);
  CUlaunchAttribute attr{};
  if (pdl) {
    attr.id = CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION;
    attr.value.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
  }
  CUresult cr = cuLaunchKernelEx(&cfg, f, params, nullptr);
  if (cr != CUDA_SUCCESS) {
    err = std::string("cuLaunchKernelEx(") + what + ") failed (cr=" + std::to_string(cr) + ")";
    return false;
  }
  return true;
}

}  // namespace

struct Dsv41Exl3Kernels::Impl {
  CUmodule mod_lin = nullptr;
  CUmodule mod_grp = nullptr;
  CUmodule mod_ex = nullptr;
  CUmodule mod_cb = nullptr;

  // linear.cubin
  CUfunction pf_rot_in = nullptr;
  CUfunction pf_unpack[17][3]{};

  // linear_grouped.cubin
  CUfunction grp_rot_many = nullptr;
  CUfunction grp_glinear[17][3][2]{};

  // experts.cubin & experts_cb.cubin
  CUfunction ex_group_count = nullptr;
  CUfunction ex_group_place = nullptr;
  CUfunction ex_work_list = nullptr;
  CUfunction ex_rot_in = nullptr;
  CUfunction ex_gateup_epi = nullptr;
  CUfunction ex_down_comb = nullptr;
  CUfunction ex_decode_prep = nullptr;
  CUfunction ex_mma[3]{};
  CUfunction ex_rows[3]{};
  CUfunction ex_cp[3][2]{};

  void unload() {
    if (mod_lin) { cuModuleUnload(mod_lin); mod_lin = nullptr; }
    if (mod_grp) { cuModuleUnload(mod_grp); mod_grp = nullptr; }
    if (mod_ex) { cuModuleUnload(mod_ex); mod_ex = nullptr; }
    if (mod_cb) { cuModuleUnload(mod_cb); mod_cb = nullptr; }
  }

  bool load(const std::string& kit_dir, std::string& err) {
    unload();
    cudaFree(nullptr);  // ensure context active

    // 1. linear.cubin
    {
      std::vector<uint8_t> bytes;
      if (!read_file_bytes(kit_dir + "/cubins/linear.cubin", bytes, err)) return false;
      if (cuModuleLoadData(&mod_lin, bytes.data()) != CUDA_SUCCESS) {
        err = "cuModuleLoadData(linear.cubin) failed";
        return false;
      }
      std::vector<std::string> syms;
      if (!scan_elf_func_symbols(bytes, syms)) {
        err = "ELF scan failed on linear.cubin";
        return false;
      }
      for (const auto& name : syms) {
        if (name.find("rot_in_kernel") != std::string::npos) {
          cuModuleGetFunction(&pf_rot_in, mod_lin, name.c_str());
        } else if (auto pos = name.find("unpack_kernelILi"); pos != std::string::npos) {
          int64_t t[2]{};
          if (parse_template_args(std::string_view(name).substr(pos + 13), t, 2) &&
              t[0] >= 0 && t[0] <= 16 && t[1] >= 0 && t[1] <= 2) {
            cuModuleGetFunction(&pf_unpack[t[0]][t[1]], mod_lin, name.c_str());
          }
        }
      }
      if (!pf_rot_in) {
        err = "missing rot_in_kernel in linear.cubin";
        return false;
      }
    }

    // 2. linear_grouped.cubin
    {
      std::vector<uint8_t> bytes;
      if (!read_file_bytes(kit_dir + "/cubins/linear_grouped.cubin", bytes, err)) return false;
      if (cuModuleLoadData(&mod_grp, bytes.data()) != CUDA_SUCCESS) {
        err = "cuModuleLoadData(linear_grouped.cubin) failed";
        return false;
      }
      std::vector<std::string> syms;
      if (!scan_elf_func_symbols(bytes, syms)) {
        err = "ELF scan failed on linear_grouped.cubin";
        return false;
      }
      for (const auto& name : syms) {
        if (name.find("rot_many_kernel") != std::string::npos) {
          cuModuleGetFunction(&grp_rot_many, mod_grp, name.c_str());
        } else if (auto pos = name.find("glinear_kernelILi"); pos != std::string::npos) {
          int64_t t[3]{};
          if (parse_template_args(std::string_view(name).substr(pos + 14), t, 3) &&
              t[0] >= 0 && t[0] <= 16 && t[1] >= 0 && t[1] <= 2 && (t[2] == 4 || t[2] == 8)) {
            cuModuleGetFunction(&grp_glinear[t[0]][t[1]][t[2] == 8 ? 1 : 0], mod_grp, name.c_str());
          }
        }
      }
      if (!grp_rot_many) {
        err = "missing rot_many_kernel in linear_grouped.cubin";
        return false;
      }
    }

    // 3. experts.cubin
    {
      std::vector<uint8_t> bytes;
      if (!read_file_bytes(kit_dir + "/cubins/experts.cubin", bytes, err)) return false;
      if (cuModuleLoadData(&mod_ex, bytes.data()) != CUDA_SUCCESS) {
        err = "cuModuleLoadData(experts.cubin) failed";
        return false;
      }
      std::vector<std::string> syms;
      if (!scan_elf_func_symbols(bytes, syms)) {
        err = "ELF scan failed on experts.cubin";
        return false;
      }
      for (const auto& name : syms) {
        if (name.find("18group_count_kernelE") != std::string::npos)
          cuModuleGetFunction(&ex_group_count, mod_ex, name.c_str());
        else if (name.find("18group_place_kernelE") != std::string::npos)
          cuModuleGetFunction(&ex_group_place, mod_ex, name.c_str());
        else if (name.find("16work_list_kernelE") != std::string::npos)
          cuModuleGetFunction(&ex_work_list, mod_ex, name.c_str());
        else if (name.find("13rot_in_kernelI13__nv_bfloat16E") != std::string::npos)
          cuModuleGetFunction(&ex_rot_in, mod_ex, name.c_str());
        else if (name.find("22gateup_epilogue_kernelE") != std::string::npos)
          cuModuleGetFunction(&ex_gateup_epi, mod_ex, name.c_str());
        else if (name.find("19down_combine_kernelE") != std::string::npos)
          cuModuleGetFunction(&ex_down_comb, mod_ex, name.c_str());
        else if (name.find("18decode_prep_kernelI13__nv_bfloat16E") != std::string::npos)
          cuModuleGetFunction(&ex_decode_prep, mod_ex, name.c_str());
      }
      if (!ex_group_count || !ex_group_place || !ex_work_list || !ex_rot_in || !ex_gateup_epi ||
          !ex_down_comb || !ex_decode_prep) {
        err = "missing required expert helper kernel in experts.cubin";
        return false;
      }
    }

    // 4. experts_cb.cubin
    {
      std::vector<uint8_t> bytes;
      if (!read_file_bytes(kit_dir + "/cubins/experts_cb.cubin", bytes, err)) return false;
      if (cuModuleLoadData(&mod_cb, bytes.data()) != CUDA_SUCCESS) {
        err = "cuModuleLoadData(experts_cb.cubin) failed";
        return false;
      }
      std::vector<std::string> syms;
      if (!scan_elf_func_symbols(bytes, syms)) {
        err = "ELF scan failed on experts_cb.cubin";
        return false;
      }
      for (const auto& name : syms) {
        if (auto pos = name.find("18grouped_mma_kernelI"); pos != std::string::npos) {
          int64_t t[5]{};
          if (parse_template_args(std::string_view(name).substr(pos + 20), t, 5) &&
              t[0] == kCodebookMul1 && t[3] == 1 && t[4] == 4) {
            cuModuleGetFunction(&ex_mma[expert_range(t[1], t[2])], mod_cb, name.c_str());
          }
        } else if (auto pos = name.find("19grouped_rows_kernelI"); pos != std::string::npos) {
          int64_t t[8]{};
          if (parse_template_args(std::string_view(name).substr(pos + 21), t, 8) &&
              t[0] == kCodebookMul1 && t[1] == 8 && t[2] == 4 && t[3] == 1 && t[6] == 2 &&
              t[7] == 0) {
            cuModuleGetFunction(&ex_rows[expert_range(t[4], t[5])], mod_cb, name.c_str());
          }
        } else if (auto pos = name.find("17grouped_cp_kernelI"); pos != std::string::npos) {
          int64_t t[7]{};
          if (parse_template_args(std::string_view(name).substr(pos + 19), t, 7) &&
              t[0] == kCodebookMul1 && t[1] == 8 && t[2] == 4 && t[3] == kDecodeStages &&
              t[6] >= 1 && t[6] <= 2) {
            cuModuleGetFunction(&ex_cp[expert_range(t[4], t[5])][t[6] - 1], mod_cb, name.c_str());
          }
        }
      }
    }
    return true;
  }

  bool rot_many(Stream stream, const Exl3Call* calls, size_t ncalls, size_t m, bool pdl,
                std::string& err) const {
    if (ncalls == 0 || ncalls > kGMax) {
      err = "invalid rot_many call count";
      return false;
    }
    RArgs a{};
    a.n = static_cast<int32_t>(ncalls);
    a.M = static_cast<int32_t>(m);
    size_t warps = 0;
    for (size_t i = 0; i < ncalls; ++i) {
      const auto& c = calls[i];
      a.l[i].x = c.x;
      a.l[i].suh = c.layer.suh;
      a.l[i].xh = c.xh;
      a.l[i].ldx = c.ldx;
      a.l[i].x_dtype = static_cast<int32_t>(c.x_dtype);
      a.l[i].K = static_cast<int32_t>(c.layer.k);
      a.l[i].first = static_cast<int32_t>(warps);
      warps += m * (c.layer.k / 128);
    }
    void* params[1] = {&a};
    return cu_launch(grp_rot_many, static_cast<uint32_t>((warps + 3) / 4), 1, 1, 128, 0, pdl,
                     stream, params, "exl3_rot_many", err);
  }

  bool glinear(Stream stream, const Exl3Call* calls, size_t ncalls, size_t m, uint64_t z, bool pdl,
               bool discard, std::string& err) const {
    bool done[kGMax]{};
    for (size_t i = 0; i < ncalls; ++i) {
      if (done[i]) continue;
      const auto& first = calls[i];
      auto [fsk, fwk] = linear_plan(first.layer.k, first.layer.plan_n ? first.layer.plan_n : first.layer.n);
      (void)fsk;
      GArgs a{};
      a.M = static_cast<int32_t>(m);
      size_t blocks = 0;
      uint64_t zoff = 0;
      bool any_z = false;
      for (size_t j = i; j < ncalls; ++j) {
        if (done[j]) continue;
        const auto& c = calls[j];
        auto [jsk, jwk] = linear_plan(c.layer.k, c.layer.plan_n ? c.layer.plan_n : c.layer.n);
        if (c.layer.k2 != first.layer.k2 || jwk != fwk) continue;
        done[j] = true;
        auto [sk_str, snb_str] = linear_strides(c.layer);
        int idx = a.n++;
        auto& g = a.l[idx];
        g.xh = c.xh;
        g.ldx = static_cast<int64_t>(c.layer.k);
        g.T = c.layer.words;
        g.stride_k = sk_str;
        g.stride_nb = snb_str;
        g.svh = c.layer.svh;
        g.y = c.y;
        g.y_dtype = static_cast<int32_t>(c.y_dtype);
        g.ldy = c.ldy;
        g.K = static_cast<int32_t>(c.layer.k);
        g.N = static_cast<int32_t>(c.layer.n);
        g.SK = static_cast<int32_t>(jsk);
        g.counters = c.counters;
        g.first = static_cast<int32_t>(blocks);
        if (c.rot.active) {
          g.rsuh = c.rot.suh;
          g.rxh = c.rot.xh;
          g.ldr = c.rot.ldr;
          g.roff = static_cast<int32_t>(c.rot.off);
        }
        if (c.rope.active) {
          g.rcos = c.rope.cos;
          g.rsin = c.rope.sin;
          g.rpos = c.rope.pos;
          g.rhd = static_cast<int32_t>(c.rope.hd);
          g.rrd = static_cast<int32_t>(c.rope.rd);
        }
        if (jsk > 1) {
          g.Z = z + zoff * 4ull;
          zoff += static_cast<uint64_t>(jsk) * m * c.layer.n;
          any_z = true;
        }
        blocks += (c.layer.n / 128) * jsk;
      }
      a.discard = (discard && any_z) ? 1 : 0;
      CUfunction fn = grp_glinear[first.layer.k2][kCodebookMul1][fwk == 8 ? 1 : 0];
      if (!fn) {
        err = "missing glinear kernel for k2=" + std::to_string(first.layer.k2);
        return false;
      }
      uint32_t smem = static_cast<uint32_t>(fwk * std::min<size_t>(m, 8) * 128 * 4);
      void* params[1] = {&a};
      if (!cu_launch(fn, static_cast<uint32_t>(blocks), 1, 1, fwk * 32, smem, pdl, stream, params,
                     "exl3_glinear", err))
        return false;
    }
    return true;
  }

  bool rot_in(Stream stream, uint64_t x, Exl3DType x_dtype, size_t ldx, uint64_t suh, uint64_t xh,
              size_t m, size_t kdim, std::string& err) const {
    int32_t dt = static_cast<int32_t>(x_dtype);
    int64_t ldx64 = static_cast<int64_t>(ldx);
    int32_t ki = static_cast<int32_t>(kdim);
    void* params[6] = {&x, &dt, &ldx64, &suh, &xh, &ki};
    return cu_launch(pf_rot_in, static_cast<uint32_t>((kdim / 128 + 3) / 4),
                     static_cast<uint32_t>(m), 1, 128, 0, false, stream, params, "exl3_rot_in",
                     err);
  }

  bool unpack(Stream stream, const Dsv41Linear& l, uint64_t w_fp16_out, std::string& err) const {
    CUfunction fn = pf_unpack[l.k2][kCodebookMul1];
    if (!fn) {
      err = "missing unpack kernel for k2=" + std::to_string(l.k2);
      return false;
    }
    auto [sk, snb] = linear_strides(l);
    uint64_t words = l.words;
    int32_t n = static_cast<int32_t>(l.n);
    void* params[5] = {&words, &w_fp16_out, &n, &sk, &snb};
    return cu_launch(fn, l.n / 16, l.k / 16, 1, 32, 0, false, stream, params, "exl3_unpack", err);
  }

  bool experts_prompt(Stream stream, const Dsv41Experts& ex, const Exl3PromptScratch& sc,
                      uint64_t x, size_t x_stride, uint64_t pick, uint64_t wts, uint64_t out,
                      size_t r, float swiglu_limit, std::string& err) const {
    const size_t d = ex.dims, inter = ex.width, e = ex.count, slots = sc.slots;
    size_t cgu[4], cd[4];
    if (!expert_config(d, inter, true, cgu) || !expert_config(inter, d, false, cd)) {
      err = "unsupported expert tile config";
      return false;
    }
    const size_t p = r * slots;
    const size_t maxu = std::min(p, e);
    const size_t maxm = Exl3PromptScratch::member_stride(r);
    const size_t n_gu = Exl3PromptScratch::list_len(p, maxu, 64);
    const size_t n_d = Exl3PromptScratch::list_len(p, maxu, 32);
    CUfunction f_mma = ex_mma[expert_range(ex.k2_gu[0], ex.k2_gu[1])];
    CUfunction f_dn = ex_rows[expert_range(ex.k2_d[0], ex.k2_d[1])];
    if (!f_mma || !f_dn) {
      err = "missing prompt expert cubin kernel";
      return false;
    }

    int32_t pi = static_cast<int32_t>(p), si = static_cast<int32_t>(slots),
            ei = static_cast<int32_t>(e), maxmi = static_cast<int32_t>(maxm),
            maxui = static_cast<int32_t>(maxu), di = static_cast<int32_t>(d),
            ii = static_cast<int32_t>(inter), xsti = static_cast<int32_t>(x_stride);
    {
      uint64_t counts = sc.counts;
      void* prm[3] = {&pick, &counts, &pi};
      if (!cu_launch(ex_group_count, static_cast<uint32_t>(e), 1, 1, 256, 0, false, stream, prm,
                     "ex_group_count", err))
        return false;
    }
    {
      uint64_t counts = sc.counts, ids = sc.ids, cnt = sc.count, mem = sc.members;
      void* prm[9] = {&pick, &counts, &ids, &cnt, &mem, &pi, &si, &ei, &maxmi};
      if (!cu_launch(ex_group_place, static_cast<uint32_t>(e), 1, 1, 256, 0, false, stream, prm,
                     "ex_group_place", err))
        return false;
    }
    {
      uint64_t counts = sc.counts, ids = sc.ids, cnt = sc.count, wgu = sc.work_gu, wd = sc.work_d;
      int32_t rgu = 64, ngu = static_cast<int32_t>(n_gu), rd = 32, nd = static_cast<int32_t>(n_d),
              skip = -1;
      void* prm[11] = {&counts, &ids, &cnt, &maxui, &wgu, &rgu, &ngu, &wd, &rd, &nd, &skip};
      if (!cu_launch(ex_work_list, 1, 1, 1, 1024, 0, false, stream, prm, "ex_work_list", err))
        return false;
    }
    {
      uint64_t suhg = ex.suh_g, suhu = ex.suh_u, xg = sc.xg, xu = sc.xu;
      void* prm[10] = {&x, &xsti, &pick, &suhg, &suhu, &xg, &xu, &di, &si, &ei};
      if (!cu_launch(ex_rot_in, static_cast<uint32_t>(p), static_cast<uint32_t>(d / 128), 2, 32, 0,
                     false, stream, prm, "ex_rot_in", err))
        return false;
    }
    if (n_gu > 0) {
      uint64_t xg = sc.xg, xu = sc.xu, gp = ex.gate_ptr, up = ex.up_ptr, gk = ex.gate_k2,
               uk = ex.up_k2, ids = sc.ids, cnt = sc.count, mem = sc.members, z = sc.z,
               wgu = sc.work_gu;
      int32_t sk = static_cast<int32_t>(cgu[2]), wk = static_cast<int32_t>(cgu[1]),
              ngu = static_cast<int32_t>(n_gu);
      void* prm[19] = {&xg, &xu, &gp, &up, &gk, &uk, &ids, &cnt, &mem, &z,
                       &di, &ii, &pi, &sk, &wk, &maxmi, &si, &ngu, &wgu};
      if (!cu_launch(f_mma, 1, static_cast<uint32_t>(inter / 64), static_cast<uint32_t>(n_gu * 2),
                     256, 0, false, stream, prm, "ex_mma", err))
        return false;
    }
    {
      uint64_t z = sc.z, svhg = ex.svh_g, svhu = ex.svh_u, suhd = ex.suh_d, xd = sc.xd;
      int32_t one = 1, act_f32 = 1;
      void* prm[12] = {&z, &pick, &svhg, &svhu, &suhd, &xd, &pi, &ii, &one, &ei, &swiglu_limit,
                       &act_f32};
      if (!cu_launch(ex_gateup_epi, static_cast<uint32_t>(p), static_cast<uint32_t>(inter / 128), 1,
                     32, 0, false, stream, prm, "ex_gateup_epi", err))
        return false;
    }
    if (n_d > 0) {
      uint64_t xd = sc.xd, dp = ex.down_ptr, dk = ex.down_k2, ids = sc.ids, cnt = sc.count,
               mem = sc.members, z = sc.z, wd = sc.work_d;
      int32_t one = 1, nd = static_cast<int32_t>(n_d);
      void* prm[18] = {&xd, &xd, &dp, &dp, &dk, &dk, &ids, &cnt, &mem, &z,
                       &ii, &di, &pi, &one, &maxmi, &si, &nd, &wd};
      if (!cu_launch(f_dn, 1, static_cast<uint32_t>(d / 128), static_cast<uint32_t>(n_d), 128, 0,
                     false, stream, prm, "ex_down_rows", err))
        return false;
    }
    {
      uint64_t z = sc.z, svhd = ex.svh_d, noy = sc.no_y, zero64 = 0;
      int32_t one = 1, zero = 0;
      void* prm[13] = {&z, &pick, &svhd, &noy, &wts, &zero64, &out, &pi, &di, &one, &ei, &si,
                       &zero};
      if (!cu_launch(ex_down_comb, static_cast<uint32_t>(r), static_cast<uint32_t>(d / 128), 1,
                     static_cast<uint32_t>(32 * slots), 0, false, stream, prm, "ex_down_comb", err))
        return false;
    }
    return true;
  }

  bool experts_decode(Stream stream, const Dsv41Experts& ex, const Exl3DecodeScratch& sc,
                      uint64_t x, size_t x_stride, uint64_t pick, uint64_t wts, uint64_t out,
                      size_t r, float swiglu_limit, std::string& err) const {
    const size_t d = ex.dims, inter = ex.width, e = ex.count, slots = sc.slots;
    size_t cgu[4], cd[4];
    if (!expert_config(d, inter, true, cgu) || !expert_config(inter, d, false, cd)) {
      err = "unsupported decode expert tile config";
      return false;
    }
    const size_t p = r * slots;
    const size_t maxu = std::min(p, e);
    const size_t mt = (r + 15) / 16;
    CUfunction f_gu = ex_cp[expert_range(ex.k2_gu[0], ex.k2_gu[1])][0];
    CUfunction f_dn = ex_cp[expert_range(ex.k2_d[0], ex.k2_d[1])][1];
    if (!f_gu || !f_dn) {
      err = "missing decode expert cp kernel";
      return false;
    }

    int32_t xsti = static_cast<int32_t>(x_stride), di = static_cast<int32_t>(d),
            ii = static_cast<int32_t>(inter), si = static_cast<int32_t>(slots),
            ei = static_cast<int32_t>(e), ri = static_cast<int32_t>(r),
            pi = static_cast<int32_t>(p), one = 1;
    // 1. decode_prep
    {
      uint64_t suhg = ex.suh_g, suhu = ex.suh_u, xg = sc.xg, xu = sc.xu, ids = sc.ids,
               cnt = sc.count, mem = sc.members, y = sc.y, zero64 = 0, ep = sc.epoch;
      void* prm[22] = {&x,  &xsti, &pick, &suhg, &suhu, &xg, &xu,  &di, &si,  &ei,  &ri,
                       &ids, &cnt,  &mem,  &ri,   &wts,  &y,  &zero64, &out, &di, &one, &ep};
      const uint32_t blocks = static_cast<uint32_t>(1 + (p * (d / 128) * 2 + 7) / 8);
      if (!cu_launch(ex_decode_prep, blocks, 1, 1, 256, static_cast<uint32_t>(2 * p * 4), false,
                     stream, prm, "ex_decode_prep", err))
        return false;
    }
    // 2. gate/up fused cp_kernel (PDL)
    {
      uint64_t xg = sc.xg, xu = sc.xu, gp = ex.gate_ptr, up = ex.up_ptr, gk = ex.gate_k2,
               uk = ex.up_k2, ids = sc.ids, cnt = sc.count, mem = sc.members, z = sc.z;
      int32_t sk = static_cast<int32_t>(cgu[2]);
      DecodeEpi epi{};
      epi.pick = pick;
      epi.E = ei;
      epi.svh_g = ex.svh_g;
      epi.svh_u = ex.svh_u;
      epi.suh_d = ex.suh_d;
      epi.xd = sc.xd;
      epi.limit = swiglu_limit;
      epi.act_mode = 1;
      epi.cnt = sc.cnt_gu;
      epi.ready = sc.ready;
      epi.ready_cnt = sc.ready_cnt;
      epi.epoch = sc.epoch;
      epi.discard = (8 * cgu[2] <= 32) ? 1 : 0;
      void* prm[17] = {&xg, &xu, &gp, &up, &gk, &uk, &ids, &cnt, &mem, &z,
                       &di, &ii, &pi, &sk, &ri, &si, &epi};
      if (!cu_launch(f_gu, static_cast<uint32_t>(maxu), static_cast<uint32_t>(inter / 128),
                     static_cast<uint32_t>(2 * cgu[2] * mt), 128, 0, true, stream, prm,
                     "ex_cp_gateup", err))
        return false;
    }
    // 3. down fused cp_kernel (PDL)
    {
      uint64_t xd = sc.xd, dp = ex.down_ptr, dk = ex.down_k2, ids = sc.ids, cnt = sc.count,
               mem = sc.members, z = sc.z;
      DecodeEpi epi{};
      epi.pick = pick;
      epi.E = ei;
      epi.svh_d = ex.svh_d;
      epi.y = sc.y;
      epi.wts = wts;
      epi.out = out;
      epi.store_y = 1;
      epi.cnt = sc.cnt_d;
      epi.ready = sc.ready;
      epi.ready_cnt = sc.ready_cnt;
      epi.epoch = sc.epoch;
      epi.discard = (4 * slots <= 32) ? 1 : 0;
      void* prm[17] = {&xd, &xd, &dp, &dp, &dk, &dk, &ids, &cnt, &mem, &z,
                       &ii, &di, &pi, &one, &ri, &si, &epi};
      if (!cu_launch(f_dn, static_cast<uint32_t>(maxu), static_cast<uint32_t>(d / 128),
                     static_cast<uint32_t>(mt), 128, 0, true, stream, prm, "ex_cp_down", err))
        return false;
    }
    return true;
  }
};

#else

struct Dsv41Exl3Kernels::Impl {
  void unload() {}
  bool load(const std::string&, std::string& err) { err = "EXL3 requires CUDA"; return false; }
  bool rot_many(Stream, const Exl3Call*, size_t, size_t, bool, std::string& err) const { err = "no CUDA"; return false; }
  bool glinear(Stream, const Exl3Call*, size_t, size_t, uint64_t, bool, bool, std::string& err) const { err = "no CUDA"; return false; }
  bool rot_in(Stream, uint64_t, Exl3DType, size_t, uint64_t, uint64_t, size_t, size_t, std::string& err) const { err = "no CUDA"; return false; }
  bool unpack(Stream, const Dsv41Linear&, uint64_t, std::string& err) const { err = "no CUDA"; return false; }
  bool experts_prompt(Stream, const Dsv41Experts&, const Exl3PromptScratch&, uint64_t, size_t, uint64_t, uint64_t, uint64_t, size_t, float, std::string& err) const { err = "no CUDA"; return false; }
  bool experts_decode(Stream, const Dsv41Experts&, const Exl3DecodeScratch&, uint64_t, size_t, uint64_t, uint64_t, uint64_t, size_t, float, std::string& err) const { err = "no CUDA"; return false; }
};

#endif

Dsv41Exl3Kernels::Dsv41Exl3Kernels() : impl_(std::make_unique<Impl>()) {}
Dsv41Exl3Kernels::~Dsv41Exl3Kernels() { unload(); }
bool Dsv41Exl3Kernels::load(const std::string& kit_dir, std::string& err) { return impl_->load(kit_dir, err); }
void Dsv41Exl3Kernels::unload() { impl_->unload(); }
bool Dsv41Exl3Kernels::rot_many(Stream s, const Exl3Call* c, size_t n, size_t m, bool pdl, std::string& err) const { return impl_->rot_many(s, c, n, m, pdl, err); }
bool Dsv41Exl3Kernels::glinear(Stream s, const Exl3Call* c, size_t n, size_t m, uint64_t z, bool pdl, bool discard, std::string& err) const { return impl_->glinear(s, c, n, m, z, pdl, discard, err); }
bool Dsv41Exl3Kernels::rot_in(Stream s, uint64_t x, Exl3DType dt, size_t ldx, uint64_t suh, uint64_t xh, size_t m, size_t k, std::string& err) const { return impl_->rot_in(s, x, dt, ldx, suh, xh, m, k, err); }
bool Dsv41Exl3Kernels::unpack(Stream s, const Dsv41Linear& l, uint64_t w, std::string& err) const { return impl_->unpack(s, l, w, err); }
bool Dsv41Exl3Kernels::experts_prompt(Stream s, const Dsv41Experts& ex, const Exl3PromptScratch& sc, uint64_t x, size_t xs, uint64_t pick, uint64_t wts, uint64_t out, size_t r, float lim, std::string& err) const { return impl_->experts_prompt(s, ex, sc, x, xs, pick, wts, out, r, lim, err); }
bool Dsv41Exl3Kernels::experts_decode(Stream s, const Dsv41Experts& ex, const Exl3DecodeScratch& sc, uint64_t x, size_t xs, uint64_t pick, uint64_t wts, uint64_t out, size_t r, float lim, std::string& err) const { return impl_->experts_decode(s, ex, sc, x, xs, pick, wts, out, r, lim, err); }

}  // namespace bf::dsv41
