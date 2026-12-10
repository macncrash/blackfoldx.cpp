#include "blackfold/dsv41_aot.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#ifdef BLACKFOLD_HAS_CUDA
#include <cuda.h>
#include <cuda_runtime.h>
#endif

namespace bf::dsv41 {

#ifdef BLACKFOLD_HAS_CUDA
namespace {

struct ParamSpec {
  std::string name;
  std::string type;
  bool div16 = false;
  bool nospec = false;
};

struct ConstSpec {
  bool has_int = false;
  bool has_f32 = false;
  int64_t i64_val = 0;
  uint32_t f32_bits = 0;
};

struct Variant {
  std::string fn;
  std::string hash;
  std::string name;
  uint32_t num_warps = 4;
  uint32_t num_ctas = 1;
  uint32_t shared = 0;
  bool pdl = false;
  std::vector<ParamSpec> params;
  std::unordered_map<std::string, ConstSpec> consts;

  CUmodule mod = nullptr;
  CUfunction func = nullptr;
};

// Minimal JSON parser for aot.json
struct JCur {
  std::string_view s;
  size_t i = 0;
  void ws() {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\n' || s[i] == '\r' || s[i] == '\t')) ++i;
  }
  char peek() {
    ws();
    return i < s.size() ? s[i] : '\0';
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
      if (c == '\\' && i < s.size()) out.push_back(s[i++]);
      else out.push_back(c);
    }
    return false;
  }
  bool i64(int64_t& out) {
    ws();
    bool neg = false;
    if (i < s.size() && s[i] == '-') {
      neg = true;
      ++i;
    }
    if (i >= s.size() || !std::isdigit(static_cast<unsigned char>(s[i]))) return false;
    uint64_t acc = 0;
    while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) {
      acc = acc * 10 + static_cast<uint64_t>(s[i++] - '0');
    }
    out = neg ? -static_cast<int64_t>(acc) : static_cast<int64_t>(acc);
    return true;
  }
  bool boolean(bool& out) {
    ws();
    if (s.compare(i, 4, "true") == 0) {
      i += 4;
      out = true;
      return true;
    }
    if (s.compare(i, 5, "false") == 0) {
      i += 5;
      out = false;
      return true;
    }
    return false;
  }
  bool skip() {
    char c = peek();
    if (c == '"') {
      std::string d;
      return str(d);
    }
    if (c == '{' || c == '[') {
      char o = c, cl = (c == '{') ? '}' : ']';
      ++i;
      int d = 1;
      while (i < s.size() && d > 0) {
        if (s[i] == '"') {
          std::string tmp;
          if (!str(tmp)) return false;
          continue;
        }
        if (s[i] == o) ++d;
        else if (s[i] == cl) --d;
        ++i;
      }
      return d == 0;
    }
    if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
      int64_t v = 0;
      if (!i64(v)) return false;
      if (i < s.size() && s[i] == '.') {
        ++i;
        while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) ++i;
      }
      if (i < s.size() && (s[i] == 'e' || s[i] == 'E')) {
        ++i;
        if (i < s.size() && (s[i] == '+' || s[i] == '-')) ++i;
        while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) ++i;
      }
      return true;
    }
    if (s.compare(i, 4, "true") == 0) { i += 4; return true; }
    if (s.compare(i, 5, "false") == 0) { i += 5; return true; }
    if (s.compare(i, 4, "null") == 0) { i += 4; return true; }
    return false;
  }
};

bool parse_param(JCur& c, ParamSpec& p) {
  if (!c.eat('{')) return false;
  if (c.eat('}')) return true;
  while (true) {
    std::string k;
    if (!c.str(k) || !c.eat(':')) return false;
    if (k == "name") { if (!c.str(p.name)) return false; }
    else if (k == "type") { if (!c.str(p.type)) return false; }
    else if (k == "div16") { if (!c.boolean(p.div16)) return false; }
    else if (k == "nospec") { if (!c.boolean(p.nospec)) return false; }
    else if (!c.skip()) return false;
    if (c.eat(',')) continue;
    return c.eat('}');
  }
}

bool parse_const_val(JCur& c, ConstSpec& cs) {
  if (!c.eat('{')) return false;
  if (c.eat('}')) return true;
  while (true) {
    std::string k;
    if (!c.str(k) || !c.eat(':')) return false;
    int64_t v = 0;
    if (k == "int" && c.peek() != 'n') {
      if (!c.i64(v)) return false;
      cs.has_int = true;
      cs.i64_val = v;
    } else if (k == "f32" && c.peek() != 'n') {
      if (!c.i64(v)) return false;
      cs.has_f32 = true;
      cs.f32_bits = static_cast<uint32_t>(v);
    } else if (!c.skip()) {
      return false;
    }
    if (c.eat(',')) continue;
    return c.eat('}');
  }
}

bool parse_kernel(JCur& c, Variant& v) {
  if (!c.eat('{')) return false;
  if (c.eat('}')) return true;
  while (true) {
    std::string k;
    if (!c.str(k) || !c.eat(':')) return false;
    int64_t iv = 0;
    bool bv = false;
    if (k == "fn") { if (!c.str(v.fn)) return false; }
    else if (k == "hash") { if (!c.str(v.hash)) return false; }
    else if (k == "name") { if (!c.str(v.name)) return false; }
    else if (k == "num_warps" && c.i64(iv)) v.num_warps = static_cast<uint32_t>(iv);
    else if (k == "num_ctas" && c.i64(iv)) v.num_ctas = static_cast<uint32_t>(iv);
    else if (k == "shared" && c.i64(iv)) v.shared = static_cast<uint32_t>(iv);
    else if (k == "pdl" && c.boolean(bv)) v.pdl = bv;
    else if (k == "params") {
      if (!c.eat('[')) return false;
      if (!c.eat(']')) {
        while (true) {
          ParamSpec p;
          if (!parse_param(c, p)) return false;
          v.params.push_back(std::move(p));
          if (c.eat(',')) continue;
          if (!c.eat(']')) return false;
          break;
        }
      }
    } else if (k == "consts") {
      if (!c.eat('{')) return false;
      if (!c.eat('}')) {
        while (true) {
          std::string ck;
          ConstSpec cs;
          if (!c.str(ck) || !c.eat(':') || !parse_const_val(c, cs)) return false;
          v.consts.emplace(std::move(ck), cs);
          if (c.eat(',')) continue;
          if (!c.eat('}')) return false;
          break;
        }
      }
    } else if (!c.skip()) {
      return false;
    }
    if (c.eat(',')) continue;
    return c.eat('}');
  }
}

const ParamSpec* find_param(const Variant& v, const char* name) {
  for (const auto& p : v.params) {
    if (p.name == name) return &p;
  }
  return nullptr;
}

bool exact_match(const Variant& v, const AotArg* args, size_t nargs, const AotConst* consts,
                 size_t nconsts) {
  for (size_t i = 0; i < nconsts; ++i) {
    auto it = v.consts.find(consts[i].name);
    if (it == v.consts.end()) return false;
    if (consts[i].is_f32) {
      if (!it->second.has_f32 || it->second.f32_bits != consts[i].f32_bits) return false;
    } else {
      if (!it->second.has_int || it->second.i64_val != consts[i].i64_val) return false;
    }
  }
  size_t runtime = 0;
  for (size_t i = 0; i < nargs; ++i) {
    const auto& a = args[i];
    const ParamSpec* p = find_param(v, a.name);
    switch (a.kind) {
      case AotArg::Kind::I32: {
        if (!p) {
          auto it = v.consts.find(a.name);
          if (it == v.consts.end() || !it->second.has_int || a.i32_val != 1 ||
              it->second.i64_val != 1)
            return false;
          continue;
        }
        if (p->type != "i32") return false;
        if (!p->nospec && a.i32_val == 1) return false;
        const bool d16 = !p->nospec && (a.i32_val % 16) == 0;
        if (p->div16 != d16) return false;
        break;
      }
      case AotArg::Kind::Ptr: {
        if (!p || p->type != a.ptr_ty) return false;
        if (p->div16 != ((a.u64_val % 16) == 0)) return false;
        break;
      }
      case AotArg::Kind::F32: {
        if (!p || p->type != "fp32") return false;
        break;
      }
      case AotArg::Kind::U64: {
        if (!p || p->type != "u64") return false;
        if (p->div16 != ((a.u64_val % 16) == 0)) return false;
        break;
      }
    }
    ++runtime;
  }
  return runtime == v.params.size();
}

int fits_score(const Variant& v, const AotArg* args, size_t nargs, const AotConst* consts,
               size_t nconsts) {
  for (size_t i = 0; i < nconsts; ++i) {
    auto it = v.consts.find(consts[i].name);
    if (it == v.consts.end()) return -1;
    if (consts[i].is_f32) {
      if (!it->second.has_f32 || it->second.f32_bits != consts[i].f32_bits) return -1;
    } else {
      if (!it->second.has_int || it->second.i64_val != consts[i].i64_val) return -1;
    }
  }
  int held = 0;
  size_t runtime = 0;
  for (size_t i = 0; i < nargs; ++i) {
    const auto& a = args[i];
    const ParamSpec* p = find_param(v, a.name);
    switch (a.kind) {
      case AotArg::Kind::I32: {
        if (!p) {
          auto it = v.consts.find(a.name);
          if (it == v.consts.end() || !it->second.has_int || a.i32_val != 1 ||
              it->second.i64_val != 1)
            return -1;
          ++held;
          continue;
        }
        if (p->type != "i32") return -1;
        const bool d16 = !p->nospec && a.i32_val != 1 && (a.i32_val % 16) == 0;
        if (p->div16 && !d16) return -1;
        if (p->div16 == d16 && (p->nospec || a.i32_val != 1)) ++held;
        break;
      }
      case AotArg::Kind::Ptr: {
        if (!p || p->type != a.ptr_ty) return -1;
        const bool d16 = (a.u64_val % 16) == 0;
        if (p->div16 && !d16) return -1;
        if (p->div16 == d16) ++held;
        break;
      }
      case AotArg::Kind::F32: {
        if (!p || p->type != "fp32") return -1;
        ++held;
        break;
      }
      case AotArg::Kind::U64: {
        if (!p || p->type != "u64") return -1;
        const bool d16 = (a.u64_val % 16) == 0;
        if (p->div16 && !d16) return -1;
        if (p->div16 == d16) ++held;
        break;
      }
    }
    ++runtime;
  }
  return (runtime == v.params.size()) ? held : -1;
}

}  // namespace

struct Dsv41AotSet::Impl {
  std::vector<Variant> variants;
  std::unordered_map<std::string, std::vector<size_t>> by_fn;

  void unload() {
    for (auto& v : variants) {
      if (v.mod) {
        cuModuleUnload(v.mod);
        v.mod = nullptr;
        v.func = nullptr;
      }
    }
    variants.clear();
    by_fn.clear();
  }

  bool load(const std::string& aot_dir, std::string& err) {
    unload();
    // Ensure CUDA runtime/driver context is initialized on device 0.
    cudaFree(nullptr);
    CUdevice dev = 0;
    if (cuCtxGetDevice(&dev) != CUDA_SUCCESS) {
      err = "cuCtxGetDevice failed";
      return false;
    }
    int optin_smem = 0;
    cuDeviceGetAttribute(&optin_smem, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN, dev);

    const std::string manifest = aot_dir + "/aot.json";
    std::ifstream f(manifest);
    if (!f) {
      err = "cannot open " + manifest;
      return false;
    }
    std::ostringstream ss;
    ss << f.rdbuf();
    const std::string text = ss.str();

    JCur c{text, 0};
    if (!c.eat('{')) {
      err = "invalid aot.json";
      return false;
    }
    if (!c.eat('}')) {
      while (true) {
        std::string k;
        if (!c.str(k) || !c.eat(':')) {
          err = "malformed aot.json";
          return false;
        }
        if (k == "kernels") {
          if (!c.eat('[')) {
            err = "aot.json kernels is not array";
            return false;
          }
          if (!c.eat(']')) {
            while (true) {
              Variant v;
              if (!parse_kernel(c, v)) {
                err = "failed parsing kernel entry in aot.json";
                return false;
              }
              variants.push_back(std::move(v));
              if (c.eat(',')) continue;
              if (!c.eat(']')) {
                err = "unterminated kernels array in aot.json";
                return false;
              }
              break;
            }
          }
        } else if (!c.skip()) {
          err = "failed skipping field in aot.json";
          return false;
        }
        if (c.eat(',')) continue;
        if (!c.eat('}')) break;
        break;
      }
    }

    for (size_t idx = 0; idx < variants.size(); ++idx) {
      auto& v = variants[idx];
      const std::string cpath = aot_dir + "/cubins/" + v.hash + ".cubin";
      std::ifstream cf(cpath, std::ios::binary);
      if (!cf) {
        err = "missing Triton cubin: " + cpath;
        unload();
        return false;
      }
      std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(cf)),
                                 std::istreambuf_iterator<char>());
      CUresult cr = cuModuleLoadData(&v.mod, bytes.data());
      if (cr != CUDA_SUCCESS) {
        err = "cuModuleLoadData failed for " + cpath + " (cr=" + std::to_string(cr) + ")";
        unload();
        return false;
      }
      cr = cuModuleGetFunction(&v.func, v.mod, v.name.c_str());
      if (cr != CUDA_SUCCESS) {
        err = "cuModuleGetFunction(" + v.name + ") failed in " + cpath;
        unload();
        return false;
      }
      if (v.shared > 49152 && optin_smem > 49152) {
        cuFuncSetCacheConfig(v.func, CU_FUNC_CACHE_PREFER_SHARED);
        int static_smem = 0;
        cuFuncGetAttribute(&static_smem, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, v.func);
        cuFuncSetAttribute(v.func, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                           optin_smem - static_smem);
      }
      by_fn[v.fn].push_back(idx);
    }
    return true;
  }

  bool run(Stream stream, const char* fn_name, uint32_t gx, uint32_t gy, uint32_t gz,
           const AotArg* args, size_t nargs, const AotConst* consts, size_t nconsts,
           std::string& err) const {
    auto it = by_fn.find(fn_name);
    if (it == by_fn.end()) {
      err = std::string("unknown AOT Triton kernel: ") + fn_name;
      return false;
    }
    const Variant* chosen = nullptr;
    for (size_t idx : it->second) {
      if (exact_match(variants[idx], args, nargs, consts, nconsts)) {
        chosen = &variants[idx];
        break;
      }
    }
    if (!chosen) {
      int best_score = -1;
      for (size_t idx : it->second) {
        int sc = fits_score(variants[idx], args, nargs, consts, nconsts);
        if (sc > best_score) {
          best_score = sc;
          chosen = &variants[idx];
        }
      }
    }
    if (!chosen) {
      err = std::string("no matching AOT Triton variant for ") + fn_name;
      return false;
    }

    // Pack runtime args + 2 null Triton scratch pointers
    uint64_t storage[64];
    void* kparams[64];
    size_t np = 0;
    for (const auto& p : chosen->params) {
      const AotArg* found = nullptr;
      for (size_t i = 0; i < nargs; ++i) {
        if (p.name == args[i].name) {
          found = &args[i];
          break;
        }
      }
      if (!found || np + 2 >= 64) {
        err = std::string("missing AOT arg ") + p.name + " for " + fn_name;
        return false;
      }
      storage[np] = 0;
      switch (found->kind) {
        case AotArg::Kind::Ptr:
        case AotArg::Kind::U64:
          storage[np] = found->u64_val;
          break;
        case AotArg::Kind::I32:
          std::memcpy(&storage[np], &found->i32_val, sizeof(int32_t));
          break;
        case AotArg::Kind::F32:
          std::memcpy(&storage[np], &found->f32_val, sizeof(float));
          break;
      }
      kparams[np] = &storage[np];
      ++np;
    }
    storage[np] = 0;
    kparams[np] = &storage[np];
    ++np;
    storage[np] = 0;
    kparams[np] = &storage[np];
    ++np;

    CUlaunchConfig cfg{};
    cfg.gridDimX = gx * chosen->num_ctas;
    cfg.gridDimY = gy;
    cfg.gridDimZ = gz;
    cfg.blockDimX = 32u * chosen->num_warps;
    cfg.blockDimY = 1;
    cfg.blockDimZ = 1;
    cfg.sharedMemBytes = chosen->shared;
    cfg.hStream = reinterpret_cast<CUstream>(stream);

    CUlaunchAttribute attrs[2]{};
    unsigned nattrs = 0;
    if (chosen->pdl) {
      attrs[nattrs].id = CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION;
      attrs[nattrs].value.programmaticStreamSerializationAllowed = 1;
      ++nattrs;
    }
    if (chosen->num_ctas > 1) {
      attrs[nattrs].id = CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION;
      attrs[nattrs].value.clusterDim.x = chosen->num_ctas;
      attrs[nattrs].value.clusterDim.y = 1;
      attrs[nattrs].value.clusterDim.z = 1;
      ++nattrs;
    }
    cfg.attrs = attrs;
    cfg.numAttrs = nattrs;

    CUresult cr = cuLaunchKernelEx(&cfg, chosen->func, kparams, nullptr);
    if (cr != CUDA_SUCCESS) {
      err = std::string("cuLaunchKernelEx(") + fn_name + ") failed (cr=" + std::to_string(cr) + ")";
      return false;
    }
    return true;
  }

  bool smallest_const(const char* fn_name, const char* const_name, int64_t at_least,
                      int64_t& out) const {
    auto it = by_fn.find(fn_name);
    if (it == by_fn.end()) return false;
    bool found = false;
    int64_t best = 0;
    for (size_t idx : it->second) {
      auto cit = variants[idx].consts.find(const_name);
      if (cit == variants[idx].consts.end() || !cit->second.has_int) continue;
      int64_t v = cit->second.i64_val;
      if (v >= at_least && (!found || v < best)) {
        best = v;
        found = true;
      }
    }
    if (found) out = best;
    return found;
  }
};

#else

struct Dsv41AotSet::Impl {
  std::vector<int> variants;
  void unload() {}
  bool load(const std::string&, std::string& err) {
    err = "Dsv41AotSet requires CUDA build";
    return false;
  }
  bool run(Stream, const char*, uint32_t, uint32_t, uint32_t, const AotArg*, size_t,
           const AotConst*, size_t, std::string& err) const {
    err = "Dsv41AotSet requires CUDA build";
    return false;
  }
  bool smallest_const(const char*, const char*, int64_t, int64_t&) const { return false; }
};

#endif

Dsv41AotSet::Dsv41AotSet() : impl_(std::make_unique<Impl>()) {}
Dsv41AotSet::~Dsv41AotSet() { unload(); }
bool Dsv41AotSet::load(const std::string& aot_dir, std::string& err) {
  return impl_->load(aot_dir, err);
}
void Dsv41AotSet::unload() { impl_->unload(); }
bool Dsv41AotSet::run(Stream stream, const char* fn_name, uint32_t gx, uint32_t gy, uint32_t gz,
                      const AotArg* args, size_t nargs, const AotConst* consts, size_t nconsts,
                      std::string& err) const {
  return impl_->run(stream, fn_name, gx, gy, gz, args, nargs, consts, nconsts, err);
}
bool Dsv41AotSet::smallest_const(const char* fn_name, const char* const_name, int64_t at_least,
                                 int64_t& out) const {
  return impl_->smallest_const(fn_name, const_name, at_least, out);
}
size_t Dsv41AotSet::num_variants() const { return impl_->variants.size(); }

}  // namespace bf::dsv41
