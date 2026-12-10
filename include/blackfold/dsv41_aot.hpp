#pragma once

#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

struct CUstream_st;

namespace bf::dsv41 {

using Stream = CUstream_st*;

struct AotArg {
  enum class Kind { Ptr, I32, F32, U64 };
  const char* name = nullptr;
  Kind kind = Kind::Ptr;
  const char* ptr_ty = nullptr;
  uint64_t u64_val = 0;
  int32_t i32_val = 0;
  float f32_val = 0.0f;

  static AotArg ptr(const char* n, const char* ty, uint64_t addr) {
    AotArg a;
    a.name = n;
    a.kind = Kind::Ptr;
    a.ptr_ty = ty;
    a.u64_val = addr;
    return a;
  }
  static AotArg i32(const char* n, int32_t v) {
    AotArg a;
    a.name = n;
    a.kind = Kind::I32;
    a.i32_val = v;
    return a;
  }
  static AotArg f32(const char* n, float v) {
    AotArg a;
    a.name = n;
    a.kind = Kind::F32;
    a.f32_val = v;
    return a;
  }
  static AotArg u64(const char* n, uint64_t v) {
    AotArg a;
    a.name = n;
    a.kind = Kind::U64;
    a.u64_val = v;
    return a;
  }
};

struct AotConst {
  const char* name = nullptr;
  bool is_f32 = false;
  int64_t i64_val = 0;
  uint32_t f32_bits = 0;

  static AotConst ci(const char* n, int64_t v) {
    AotConst c;
    c.name = n;
    c.is_f32 = false;
    c.i64_val = v;
    return c;
  }
  static AotConst cf(const char* n, float v) {
    AotConst c;
    c.name = n;
    c.is_f32 = true;
    std::memcpy(&c.f32_bits, &v, 4);
    return c;
  }
};

// Loads kit/aot/aot.json + cubins/*.cubin via CUDA Driver API (Apache-2.0 Triton AOT cubins).
class Dsv41AotSet {
 public:
  Dsv41AotSet();
  ~Dsv41AotSet();
  Dsv41AotSet(const Dsv41AotSet&) = delete;
  Dsv41AotSet& operator=(const Dsv41AotSet&) = delete;

  bool load(const std::string& aot_dir, std::string& err);
  void unload();

  bool run(Stream stream, const char* fn_name, uint32_t gx, uint32_t gy, uint32_t gz,
           const AotArg* args, size_t nargs, const AotConst* consts, size_t nconsts,
           std::string& err) const;

  // Helper matching aot.Set.smallestConst
  bool smallest_const(const char* fn_name, const char* const_name, int64_t at_least,
                      int64_t& out) const;

  size_t num_variants() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace bf::dsv41
