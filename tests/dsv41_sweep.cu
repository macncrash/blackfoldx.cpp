#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "blackfold/dsv41_mxfp4.hpp"
#include "blackfold/dsv41_ops.hpp"

namespace {

#define CUDA_CHECK(expr)                                                                         \
  do {                                                                                           \
    cudaError_t _e = (expr);                                                                     \
    if (_e != cudaSuccess) {                                                                     \
      std::fprintf(stderr, "CUDA error at %s:%d (%s): %s\n", __FILE__, __LINE__, #expr,          \
                   cudaGetErrorString(_e));                                                      \
      std::exit(1);                                                                              \
    }                                                                                            \
  } while (0)

struct EnvGuard {
  std::string key;
  bool had = false;
  std::string old_val;
  explicit EnvGuard(const char* k) : key(k) {
    if (const char* v = std::getenv(k)) {
      had = true;
      old_val = v;
    }
  }
  void set(const char* v) const { setenv(key.c_str(), v, 1); }
  void unset() const { unsetenv(key.c_str()); }
  ~EnvGuard() {
    if (had)
      setenv(key.c_str(), old_val.c_str(), 1);
    else
      unsetenv(key.c_str());
  }
};

struct DevicePool {
  std::vector<void*> ptrs;
  size_t total_bytes = 0;

  uint64_t alloc(size_t bytes) {
    if (bytes == 0) bytes = 16;
    void* p = nullptr;
    CUDA_CHECK(cudaMalloc(&p, bytes));
    ptrs.push_back(p);
    total_bytes += bytes;
    return reinterpret_cast<uint64_t>(p);
  }

  template <typename T>
  uint64_t upload(const std::vector<T>& v) {
    const size_t bytes = v.size() * sizeof(T);
    const uint64_t p = alloc(bytes);
    if (bytes > 0) CUDA_CHECK(cudaMemcpy(reinterpret_cast<void*>(p), v.data(), bytes, cudaMemcpyHostToDevice));
    return p;
  }

  void free_all() {
    for (void* p : ptrs) cudaFree(p);
    ptrs.clear();
    total_bytes = 0;
  }

  ~DevicePool() { free_all(); }
};

inline float bf2f(__nv_bfloat16 x) { return __bfloat162float(x); }
inline __nv_bfloat16 f2bf(float x) { return __float2bfloat16_rn(x); }

inline float host_e2m1(uint8_t nib) {
  static constexpr float kLut[16] = {
      0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
      -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
  };
  return kLut[nib & 15u];
}

inline float host_e4m3(uint8_t b) {
  const float sign = (b & 0x80u) ? -1.0f : 1.0f;
  const int exp = (b >> 3) & 0xFu;
  const int mant = b & 0x7u;
  if (exp == 0) return sign * std::ldexp(static_cast<float>(mant), -9);
  if (exp == 15 && mant == 7) return 0.0f;
  return sign * std::ldexp(1.0f + static_cast<float>(mant) / 8.0f, exp - 7);
}

double sqnr_db(const std::vector<float>& ref, const std::vector<float>& got, float& max_abs) {
  double sig = 0.0, err = 0.0;
  max_abs = 0.0f;
  for (size_t i = 0; i < ref.size(); ++i) {
    const double d = static_cast<double>(ref[i]) - static_cast<double>(got[i]);
    sig += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    err += d * d;
    max_abs = std::max(max_abs, static_cast<float>(std::fabs(d)));
  }
  if (err == 0.0) return 120.0;
  if (sig == 0.0) return 0.0;
  return 10.0 * std::log10(sig / err);
}

double cosine_sim(const std::vector<float>& ref, const std::vector<float>& got) {
  double dot = 0.0, nr = 0.0, ng = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    const double a = ref[i], b = got[i];
    dot += a * b;
    nr += a * a;
    ng += b * b;
  }
  if (nr == 0.0 || ng == 0.0) return 0.0;
  return dot / std::sqrt(nr * ng);
}

// Fast deterministic GPU pattern fillers so 1.7 GiB MoE setup finishes in milliseconds.
__global__ void k_fill_u8(uint8_t* dst, size_t n, uint32_t seed, int mode) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = idx; i < n; i += stride) {
    uint32_t h = static_cast<uint32_t>(i) * 2654435761u ^ seed;
    h ^= h >> 16;
    h *= 2246822519u;
    h ^= h >> 13;
    uint8_t b = static_cast<uint8_t>(h & 0xFFu);
    if (mode == 1) {
      // FP8 E4M3 weight byte: avoid NaN (0x7F/0xFF) and extreme exponents
      const uint8_t sign = b & 0x80u;
      const uint8_t mag = static_cast<uint8_t>(0x18u + (b & 0x37u));
      b = static_cast<uint8_t>(sign | mag);
    } else if (mode == 2) {
      // UE8M0 scale byte in [123, 127] (0.0625 .. 1.0)
      b = static_cast<uint8_t>(123u + (b % 5u));
    } else if (mode == 3) {
      // FP8 32x32 scale byte in [118, 122]
      b = static_cast<uint8_t>(118u + (b % 5u));
    } else if (mode == 4) {
      // E4M3FN compressed KV scale in [0x10, 0x3C]
      b = static_cast<uint8_t>(0x10u + (b % 0x2Du));
    }
    dst[i] = b;
  }
}

__global__ void k_fill_bf16(uint16_t* dst, size_t n, uint32_t seed, float scale) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = idx; i < n; i += stride) {
    uint32_t h = static_cast<uint32_t>(i) * 2246822519u ^ seed;
    h ^= h >> 15;
    h *= 3266489917u;
    h ^= h >> 16;
    const float v = (static_cast<float>(static_cast<int32_t>(h & 0xFFFFu) - 32768) / 32768.0f) * scale;
    const __nv_bfloat16 b = __float2bfloat16_rn(v);
    dst[i] = *reinterpret_cast<const uint16_t*>(&b);
  }
}

__global__ void k_fill_f32(float* dst, size_t n, uint32_t seed, float lo, float hi) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = idx; i < n; i += stride) {
    uint32_t h = static_cast<uint32_t>(i) * 3266489917u ^ seed;
    h ^= h >> 16;
    h *= 2654435761u;
    const float u = static_cast<float>(h & 0xFFFFu) / 65535.0f;
    dst[i] = lo + (hi - lo) * u;
  }
}

void fill_u8(uint64_t ptr, size_t n, uint32_t seed, int mode) {
  if (n == 0) return;
  const uint32_t blocks = static_cast<uint32_t>(std::min<size_t>((n + 255) / 256, 4096));
  k_fill_u8<<<blocks, 256>>>(reinterpret_cast<uint8_t*>(ptr), n, seed, mode);
}

void fill_bf16(uint64_t ptr, size_t n, uint32_t seed, float scale) {
  if (n == 0) return;
  const uint32_t blocks = static_cast<uint32_t>(std::min<size_t>((n + 255) / 256, 4096));
  k_fill_bf16<<<blocks, 256>>>(reinterpret_cast<uint16_t*>(ptr), n, seed, scale);
}

void fill_f32(uint64_t ptr, size_t n, uint32_t seed, float lo, float hi) {
  if (n == 0) return;
  const uint32_t blocks = static_cast<uint32_t>(std::min<size_t>((n + 255) / 256, 4096));
  k_fill_f32<<<blocks, 256>>>(reinterpret_cast<float*>(ptr), n, seed, lo, hi);
}

template <typename Fn>
double bench_ms(int warmup, int iters, Fn&& fn) {
  for (int i = 0; i < warmup; ++i) fn();
  CUDA_CHECK(cudaDeviceSynchronize());
  cudaEvent_t ev0 = nullptr, ev1 = nullptr;
  CUDA_CHECK(cudaEventCreate(&ev0));
  CUDA_CHECK(cudaEventCreate(&ev1));
  CUDA_CHECK(cudaEventRecord(ev0, nullptr));
  for (int i = 0; i < iters; ++i) fn();
  CUDA_CHECK(cudaEventRecord(ev1, nullptr));
  CUDA_CHECK(cudaEventSynchronize(ev1));
  float total_ms = 0.0f;
  CUDA_CHECK(cudaEventElapsedTime(&total_ms, ev0, ev1));
  CUDA_CHECK(cudaEventDestroy(ev0));
  CUDA_CHECK(cudaEventDestroy(ev1));
  return static_cast<double>(total_ms) / static_cast<double>(std::max(1, iters));
}

// Helper to allocate a synthetic FP8 32x32 linear matrix and optionally prefill-FP4 / decode-FP4 shadows.
bf::dsv41::Dsv41Linear make_linear(DevicePool& pool, uint32_t n, uint32_t k, uint32_t seed,
                                   bool make_pf4, bool make_dec_fp4, std::string& err) {
  using bf::dsv41::Dsv41Linear;
  using bf::dsv41::Dsv41NativeKernels;
  Dsv41Linear l{};
  l.n = n;
  l.k = k;
  l.fmt = 1;
  l.words = pool.alloc(static_cast<size_t>(n) * k);
  l.scales = pool.alloc(static_cast<size_t>(n / 32) * (k / 32));
  fill_u8(l.words, static_cast<size_t>(n) * k, seed, 1);
  fill_u8(l.scales, static_cast<size_t>(n / 32) * (k / 32), seed + 17u, 3);
  if (make_pf4) {
    l.pf4_words = pool.alloc(static_cast<size_t>(n) * (k / 2));
    l.pf4_scales = pool.alloc(static_cast<size_t>(n) * (k / 32));
    if (!Dsv41NativeKernels::quantize_fp8_32x32_to_mxfp4_h32_ue8m0(nullptr, l.words, l.scales,
                                                                   l.pf4_words, l.pf4_scales, n, k,
                                                                   err)) {
      std::fprintf(stderr, "FAIL: quantize_fp8_32x32_to_mxfp4_h32_ue8m0 (%ux%u): %s\n", n, k,
                   err.c_str());
      std::exit(1);
    }
  }
  if (make_dec_fp4) {
    l.fp4_words = pool.alloc(static_cast<size_t>(n) * (k / 2));
    l.fp4_scales = pool.alloc(static_cast<size_t>(n) * (k / 32) * sizeof(__half));
    if (!Dsv41NativeKernels::quantize_fp8_32x32_to_mxfp4_f16s(nullptr, l.words, l.scales,
                                                              l.fp4_words, l.fp4_scales, n, k,
                                                              err)) {
      std::fprintf(stderr, "FAIL: quantize_fp8_32x32_to_mxfp4_f16s (%ux%u): %s\n", n, k,
                   err.c_str());
      std::exit(1);
    }
  }
  return l;
}

struct SweepResults {
  std::string gpu_name;
  int sm_major = 0;
  int sm_minor = 0;
  int warmup = 5;
  int iters = 10;
  bool all_ok = true;

  // Suite: moe
  bool has_moe = false;
  double moe_vram_gib = 0.0;
  double moe_direct_cg4_ms = 0.0, moe_direct_cg4_tflops = 0.0, moe_direct_cg4_gbs = 0.0;
  double moe_direct_cg2_ms = 0.0, moe_direct_cg2_tflops = 0.0, moe_direct_cg2_gbs = 0.0;
  double moe_direct_cg1_ms = 0.0, moe_direct_cg1_tflops = 0.0, moe_direct_cg1_gbs = 0.0;
  double moe_pair_ms = 0.0, moe_pair_tflops = 0.0, moe_pair_gbs = 0.0;
  double moe_sub_shared_ms = 0.0, moe_sub_group_ms = 0.0, moe_sub_quant_x_ms = 0.0;
  double moe_sub_w13_ms = 0.0, moe_sub_w2_ms = 0.0;
  struct MoeSweepRow {
    int mgroup = 512;
    int cg = 2;
    int fused_sh = 1;
    double ms = 0.0;
    double tflops = 0.0;
    double shared_ms = 0.0;
    double group_ms = 0.0;
    double quant_x_ms = 0.0;
    double w13_ms = 0.0;
    double w2_ms = 0.0;
  };
  std::vector<MoeSweepRow> moe_sweep;
  double moe_oea_base_ms = 0.0;
  double moe_oea_pruned_ms = 0.0;
  double moe_oea_active_frac = 1.0;
  double moe_sqnr_vs_pair = 0.0, moe_cos_vs_pair = 0.0;
  double moe_sqnr_vs_exact = 0.0, moe_cos_vs_exact = 0.0;
  bool moe_ok = true;

  // Suite: sa
  bool has_sa = false;
  double sa_vram_gib = 0.0;
  struct SaRow {
    int rows = 0;
    int n_idx = 0;
    double ms = 0.0;
    double gbs = 0.0;
    double proj_40l_ms = 0.0;
  };
  std::vector<SaRow> sa_rows;
  double sa_win_16k_mq1_ms = 0.0;
  double sa_win_16k_mq4_ms = 0.0;
  double sa_sqnr = 0.0, sa_cos = 0.0;
  bool sa_ok = true;

  // Suite: dense
  bool has_dense = false;
  double dense_vram_gib = 0.0;
  struct DenseRow {
    std::string name;
    int m = 0, n = 0, k = 0, count = 1;
    double ms = 0.0;
    double tflops = 0.0;
  };
  std::vector<DenseRow> dense_rows;
  double dense_attn_in_ms = 0.0;
  double dense_attn_out_ms = 0.0;
  double dense_total_ms = 0.0;
  double dense_sqnr = 0.0, dense_cos = 0.0;
  bool dense_ok = true;

  // Suite: decode
  bool has_decode = false;
  double decode_vram_gib = 0.0;
  struct DecodeRow {
    int r = 0;
    double routed_ms = 0.0;
    double shared_ms = 0.0;
    double experts_ms = 0.0;
    double dense_ms = 0.0;
    double total_ms = 0.0;
    double x40_ms = 0.0;
    double tok_s_per_layer = 0.0;
  };
  std::vector<DecodeRow> decode_rows;
  struct DecodeSweepRow {
    std::string label;
    int r = 0;
    double ms = 0.0;
  };
  std::vector<DecodeSweepRow> decode_sweep;
  double decode_sqnr = 0.0, decode_cos = 0.0;
  bool decode_ok = true;

  // Suite: hc
  bool has_hc = false;
  double hc_vram_gib = 0.0;
  double hc_ms = 0.0;
  double hc_gbs = 0.0;
  double hc_x80_ms = 0.0;
  double hc_sep_h32_ms = 0.0;
  double hc_fused_h32_ms = 0.0;
  double hc_sep_dual_ms = 0.0;
  double hc_fused_dual_ms = 0.0;
  bool hc_ok = true;
};

void run_suite_moe(int warmup, int iters, SweepResults& res) {
  using namespace bf::dsv41;
  constexpr int E = 384, H = 5120, W = 576, top_k = 6, slots = top_k + 1;
  constexpr int R = 16384;
  constexpr float swiglu_limit = 10.0f;

  DevicePool pool;
  Dsv41NativeKernels nk;
  std::string err;
  if (!nk.init(err)) {
    std::fprintf(stderr, "FAIL: nk.init: %s\n", err.c_str());
    std::exit(1);
  }

  Dsv41Experts ex{};
  ex.is_native = true;
  ex.count = E + 1;
  ex.dims = H;
  ex.width = W;
  const size_t w13_bytes = static_cast<size_t>(E) * W * (H / 2);
  const size_t s13_bytes = static_cast<size_t>(E) * W * (H / 32);
  const size_t w2_bytes = static_cast<size_t>(E) * H * (W / 2);
  const size_t s2_bytes = static_cast<size_t>(E) * H * (W / 32);

  ex.mxfp4_w1 = pool.alloc(w13_bytes);
  ex.mxfp4_s1 = pool.alloc(s13_bytes);
  ex.mxfp4_w3 = pool.alloc(w13_bytes);
  ex.mxfp4_s3 = pool.alloc(s13_bytes);
  ex.mxfp4_w2 = pool.alloc(w2_bytes);
  ex.mxfp4_s2 = pool.alloc(s2_bytes);
  fill_u8(ex.mxfp4_w1, w13_bytes, 101u, 0);
  fill_u8(ex.mxfp4_s1, s13_bytes, 102u, 2);
  fill_u8(ex.mxfp4_w3, w13_bytes, 103u, 0);
  fill_u8(ex.mxfp4_s3, s13_bytes, 104u, 2);
  fill_u8(ex.mxfp4_w2, w2_bytes, 105u, 0);
  fill_u8(ex.mxfp4_s2, s2_bytes, 106u, 2);

  ex.sh_w1 = make_linear(pool, W, H, 201u, true, false, err);
  ex.sh_w3 = make_linear(pool, W, H, 202u, true, false, err);
  ex.sh_w2 = make_linear(pool, H, W, 203u, true, false, err);

  const uint64_t dX = pool.alloc(static_cast<size_t>(R) * H * 2);
  const uint64_t dOut = pool.alloc(static_cast<size_t>(R) * H * 2);
  const uint64_t dScratch = pool.alloc(static_cast<size_t>(R) * slots * W * 2);
  fill_bf16(dX, static_cast<size_t>(R) * H, 301u, 0.5f);

  std::vector<int32_t> hPick(static_cast<size_t>(R) * slots);
  std::vector<float> hWts(static_cast<size_t>(R) * slots);
  std::mt19937 rng(4242);
  std::uniform_int_distribution<int> ue(0, E - 1);
  for (int r = 0; r < R; ++r) {
    int used[top_k];
    float sum = 0.0f;
    for (int s = 0; s < top_k; ++s) {
      int e = (r * 7 + s * 61 + ue(rng)) % E;
      for (int j = 0; j < s; ++j) {
        if (used[j] == e) {
          e = (e + 1) % E;
          j = -1;
        }
      }
      used[s] = e;
      hPick[static_cast<size_t>(r) * slots + s] = e;
      const float w = 0.28f - 0.03f * static_cast<float>(s);
      hWts[static_cast<size_t>(r) * slots + s] = w;
      sum += w;
    }
    for (int s = 0; s < top_k; ++s) hWts[static_cast<size_t>(r) * slots + s] /= sum;
    hPick[static_cast<size_t>(r) * slots + top_k] = E;
    hWts[static_cast<size_t>(r) * slots + top_k] = 1.0f;
  }
  const uint64_t dPick = pool.upload(hPick);
  const uint64_t dWts = pool.upload(hWts);
  CUDA_CHECK(cudaDeviceSynchronize());

  // 1. Automatic SQNR / cosine check on small R=256 slice
  {
    constexpr int Rc = 256;
    const uint64_t dOutPair = pool.alloc(static_cast<size_t>(Rc) * H * 2);
    const uint64_t dOutDir = pool.alloc(static_cast<size_t>(Rc) * H * 2);
    const uint64_t dOutRef = pool.alloc(static_cast<size_t>(Rc) * H * 4);
    const uint64_t dWs = pool.alloc(static_cast<size_t>(W) * H * 2);

    EnvGuard g_w4a4("BLACKFOLD_DSV41_PREFILL_W4A4");
    EnvGuard g_pf4("BLACKFOLD_DSV41_PREFILL_DENSE_FP4");
    EnvGuard g_dir("BLACKFOLD_DSV41_W2_DIRECT_BF16");
    EnvGuard g_cg("BLACKFOLD_DSV41_W2_COL_GROUP");
    EnvGuard g_sp("BLACKFOLD_DSV41_MOE_SUBPROF");
    g_w4a4.set("1");
    g_pf4.set("1");
    g_sp.unset();

    // Direct cg=4
    g_dir.set("1");
    g_cg.set("4");
    if (!nk.experts(nullptr, ex, dX, H, dPick, dWts, dOutDir, dScratch, Rc, slots, swiglu_limit,
                    err, dWs, true)) {
      std::fprintf(stderr, "FAIL: moe SQNR direct failed: %s\n", err.c_str());
      std::exit(1);
    }
    // Pair
    g_dir.set("0");
    if (!nk.experts(nullptr, ex, dX, H, dPick, dWts, dOutPair, dScratch, Rc, slots, swiglu_limit,
                    err, dWs, true)) {
      std::fprintf(stderr, "FAIL: moe SQNR pair failed: %s\n", err.c_str());
      std::exit(1);
    }
    // Exact BF16 TC reference
    Dsv41NativeKernels::set_force_exact_moe(true);
    if (!nk.experts(nullptr, ex, dX, H, dPick, dWts, dOutRef, dScratch, Rc, slots, swiglu_limit,
                    err, dWs, false)) {
      Dsv41NativeKernels::set_force_exact_moe(false);
      std::fprintf(stderr, "FAIL: moe SQNR exact failed: %s\n", err.c_str());
      std::exit(1);
    }
    Dsv41NativeKernels::set_force_exact_moe(false);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> hDir(Rc * H), hPair(Rc * H);
    std::vector<float> fDir(Rc * H), fPair(Rc * H), fRef(Rc * H);
    CUDA_CHECK(cudaMemcpy(hDir.data(), reinterpret_cast<void*>(dOutDir), hDir.size() * 2,
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hPair.data(), reinterpret_cast<void*>(dOutPair), hPair.size() * 2,
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(fRef.data(), reinterpret_cast<void*>(dOutRef), fRef.size() * 4,
                          cudaMemcpyDeviceToHost));
    bool all_fin = true;
    for (size_t i = 0; i < fDir.size(); ++i) {
      fDir[i] = bf2f(hDir[i]);
      fPair[i] = bf2f(hPair[i]);
      if (!std::isfinite(fDir[i]) || !std::isfinite(fPair[i])) all_fin = false;
    }
    float ma0 = 0.0f, ma1 = 0.0f;
    res.moe_sqnr_vs_pair = sqnr_db(fPair, fDir, ma0);
    res.moe_cos_vs_pair = cosine_sim(fPair, fDir);
    res.moe_sqnr_vs_exact = sqnr_db(fRef, fDir, ma1);
    res.moe_cos_vs_exact = cosine_sim(fRef, fDir);
    res.moe_ok = all_fin && res.moe_sqnr_vs_pair >= 40.0 && res.moe_cos_vs_pair >= 0.9999 &&
                 res.moe_cos_vs_exact >= 0.96;
    if (!res.moe_ok) res.all_ok = false;
  }

  // 2. Full R=16384, E=384 timings
  const double flops = static_cast<double>(R) * static_cast<double>(top_k + 1) * 6.0 *
                       static_cast<double>(H) * static_cast<double>(W);
  const double dram_bytes =
      static_cast<double>(w13_bytes * 2 + s13_bytes * 2 + w2_bytes + s2_bytes) +
      static_cast<double>(R) * H * 4.0;  // weights + X read + Out write

  EnvGuard g_w4a4("BLACKFOLD_DSV41_PREFILL_W4A4");
  EnvGuard g_pf4("BLACKFOLD_DSV41_PREFILL_DENSE_FP4");
  EnvGuard g_dir("BLACKFOLD_DSV41_W2_DIRECT_BF16");
  EnvGuard g_cg("BLACKFOLD_DSV41_W2_COL_GROUP");
  EnvGuard g_mg("BLACKFOLD_DSV41_MOE_L2_MGROUP");
  EnvGuard g_fsh("BLACKFOLD_DSV41_FUSED_SHARED_PF");
  EnvGuard g_sp("BLACKFOLD_DSV41_MOE_SUBPROF");
  g_w4a4.set("1");
  g_pf4.set("1");
  g_mg.set("128");
  g_fsh.set("1");
  g_sp.unset();

  auto run_cfg = [&](const char* dir_val, const char* cg_val, double& out_ms, double& out_tf,
                     double& out_gbs) {
    g_dir.set(dir_val);
    g_cg.set(cg_val);
    out_ms = bench_ms(warmup, iters, [&]() {
      if (!nk.experts(nullptr, ex, dX, H, dPick, dWts, dOut, dScratch, R, slots, swiglu_limit, err,
                      0, true)) {
        std::fprintf(stderr, "FAIL: moe experts (dir=%s cg=%s): %s\n", dir_val, cg_val,
                     err.c_str());
        std::exit(1);
      }
    });
    out_tf = flops / (out_ms * 1e9);
    out_gbs = dram_bytes / (out_ms * 1e6);
  };

  run_cfg("1", "4", res.moe_direct_cg4_ms, res.moe_direct_cg4_tflops, res.moe_direct_cg4_gbs);
  run_cfg("1", "2", res.moe_direct_cg2_ms, res.moe_direct_cg2_tflops, res.moe_direct_cg2_gbs);
  run_cfg("1", "1", res.moe_direct_cg1_ms, res.moe_direct_cg1_tflops, res.moe_direct_cg1_gbs);

  // Fine-grained sub-stage breakdown on Wave 2A default (MGROUP=512, CG=2, FUSED_SHARED_PF=1)
  auto run_subprof = [&](int mg, int cg, int fsh, int sp_warm, int sp_iters) {
    char mg_s[16], cg_s[16], fsh_s[16];
    std::snprintf(mg_s, sizeof(mg_s), "%d", mg);
    std::snprintf(cg_s, sizeof(cg_s), "%d", cg);
    std::snprintf(fsh_s, sizeof(fsh_s), "%d", fsh);
    g_dir.set("1");
    g_mg.set(mg_s);
    g_cg.set(cg_s);
    g_fsh.set(fsh_s);
    g_sp.unset();
    const double ms = bench_ms(sp_warm, sp_iters, [&]() {
      nk.experts(nullptr, ex, dX, H, dPick, dWts, dOut, dScratch, R, slots, swiglu_limit, err, 0,
                 true);
    });
    g_sp.set("1");
    Dsv41NativeKernels::reset_moe_subprof();
    for (int i = 0; i < std::max(1, sp_iters / 2); ++i) {
      nk.experts(nullptr, ex, dX, H, dPick, dWts, dOut, dScratch, R, slots, swiglu_limit, err, 0,
                 true);
    }
    const auto sp = Dsv41NativeKernels::get_moe_subprof();
    g_sp.unset();
    const double inv = (sp.calls > 0) ? (1.0 / static_cast<double>(sp.calls)) : 0.0;
    SweepResults::MoeSweepRow row{};
    row.mgroup = mg;
    row.cg = cg;
    row.fused_sh = fsh;
    row.ms = ms;
    row.tflops = flops / (ms * 1e9);
    row.shared_ms = sp.shared_ms * inv;
    row.group_ms = sp.group_ms * inv;
    row.quant_x_ms = sp.quant_x_ms * inv;
    row.w13_ms = sp.w13_swiglu_ms * inv;
    row.w2_ms = sp.w2_direct_ms * inv;
    return row;
  };

  {
    const auto def_sp = run_subprof(128, 2, 1, warmup, iters);
    res.moe_sub_shared_ms = def_sp.shared_ms;
    res.moe_sub_group_ms = def_sp.group_ms;
    res.moe_sub_quant_x_ms = def_sp.quant_x_ms;
    res.moe_sub_w13_ms = def_sp.w13_ms;
    res.moe_sub_w2_ms = def_sp.w2_ms;
  }

  // Wave 2B sweep: MOE_L2_MGROUP in {128, 256, 512} x W2_COL_GROUP in {1, 2, 4} + FUSED_SHARED_PF {0, 1}
  const int sw_warm = std::min(warmup, 2);
  const int sw_iters = std::min(iters, 6);
  res.moe_sweep.push_back(run_subprof(128, 2, 0, sw_warm, sw_iters));
  for (int mg : {128, 256, 512}) {
    for (int cg : {1, 2, 4}) {
      res.moe_sweep.push_back(run_subprof(mg, cg, 1, sw_warm, sw_iters));
    }
  }

  // Wave E: Prefill OEA (thresh=0.0 vs 0.78, min_k=3, renorm=1) at R=16384, E=384
  {
    std::vector<int32_t> hPickOea = hPick;
    std::vector<float> hWtsOea(static_cast<size_t>(R) * slots);
    const float decays[3] = {0.95f, 0.65f, 0.40f};
    for (int r = 0; r < R; ++r) {
      float sum = 0.0f;
      const float alpha = decays[r % 3];
      for (int s = 0; s < top_k; ++s) {
        const float w = std::exp(-alpha * static_cast<float>(s));
        hWtsOea[static_cast<size_t>(r) * slots + s] = w;
        sum += w;
      }
      for (int s = 0; s < top_k; ++s) hWtsOea[static_cast<size_t>(r) * slots + s] /= sum;
      hWtsOea[static_cast<size_t>(r) * slots + top_k] = 1.0f;
    }
    const uint64_t dPickOea = pool.upload(hPickOea);
    const uint64_t dWtsOea = pool.upload(hWtsOea);
    g_dir.set("1");
    g_mg.set("128");
    g_cg.set("4");
    g_fsh.set("1");
    g_sp.unset();
    res.moe_oea_base_ms = bench_ms(sw_warm, sw_iters, [&]() {
      nk.experts(nullptr, ex, dX, H, dPickOea, dWtsOea, dOut, dScratch, R, slots, swiglu_limit, err,
                 0, true);
    });
    if (launch_oea_prune_pick(dPickOea, dWtsOea, R, slots, top_k, 3, 0.78f, true, nullptr) != 0) {
      std::fprintf(stderr, "FAIL: launch_oea_prune_pick in sweep moe\n");
      std::exit(1);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(hPickOea.data(), reinterpret_cast<void*>(dPickOea),
                          hPickOea.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    size_t active_pairs = 0;
    for (int r = 0; r < R; ++r) {
      for (int s = 0; s < top_k; ++s) {
        if (hPickOea[static_cast<size_t>(r) * slots + s] >= 0) ++active_pairs;
      }
    }
    res.moe_oea_active_frac =
        static_cast<double>(active_pairs) / static_cast<double>(static_cast<size_t>(R) * top_k);
    res.moe_oea_pruned_ms = bench_ms(sw_warm, sw_iters, [&]() {
      nk.experts(nullptr, ex, dX, H, dPickOea, dWtsOea, dOut, dScratch, R, slots, swiglu_limit, err,
                 0, true);
    });
  }

  // Pair path last (allocates 960 MiB w2_pair_bf16 inside nk workspace, freed on suite exit)
  g_mg.set("128");
  g_fsh.set("1");
  run_cfg("0", "2", res.moe_pair_ms, res.moe_pair_tflops, res.moe_pair_gbs);

  size_t free_b = 0, total_b = 0;
  cudaMemGetInfo(&free_b, &total_b);
  res.moe_vram_gib = static_cast<double>(pool.total_bytes) / (1024.0 * 1024.0 * 1024.0);
  res.has_moe = true;

  std::printf("\n=== SUITE: moe (R=%d, E=%d, H=%d, W=%d, top_k=%d, pool=%.2f GiB) ===\n", R, E, H,
              W, top_k, res.moe_vram_gib);
  std::printf("  %-20s %9s %10s %10s %10s\n", "Variant", "ms/layer", "TFLOPS", "GB/s", "x40L ms");
  std::printf("  %-20s %9.3f %10.1f %10.1f %10.1f\n", "W2_DIRECT cg=4", res.moe_direct_cg4_ms,
              res.moe_direct_cg4_tflops, res.moe_direct_cg4_gbs, res.moe_direct_cg4_ms * 40.0);
  std::printf("  %-20s %9.3f %10.1f %10.1f %10.1f\n", "W2_DIRECT cg=2", res.moe_direct_cg2_ms,
              res.moe_direct_cg2_tflops, res.moe_direct_cg2_gbs, res.moe_direct_cg2_ms * 40.0);
  std::printf("  %-20s %9.3f %10.1f %10.1f %10.1f\n", "W2_DIRECT cg=1", res.moe_direct_cg1_ms,
              res.moe_direct_cg1_tflops, res.moe_direct_cg1_gbs, res.moe_direct_cg1_ms * 40.0);
  std::printf("  %-20s %9.3f %10.1f %10.1f %10.1f\n", "W2_PAIR (FP8-red)", res.moe_pair_ms,
              res.moe_pair_tflops, res.moe_pair_gbs, res.moe_pair_ms * 40.0);
  std::printf(
      "  Sub-profile (mg=128 cg=2 fsh=1): shared=%.3f ms | group=%.3f ms | quant_x=%.3f ms | "
      "w13=%.3f ms | w2=%.3f ms (sum=%.3f ms)\n",
      res.moe_sub_shared_ms, res.moe_sub_group_ms, res.moe_sub_quant_x_ms, res.moe_sub_w13_ms,
      res.moe_sub_w2_ms,
      res.moe_sub_shared_ms + res.moe_sub_group_ms + res.moe_sub_quant_x_ms + res.moe_sub_w13_ms +
          res.moe_sub_w2_ms);
  std::printf("\n  --- Wave 2A MoE Sweep (MGROUP x COL_GROUP x FUSED_SHARED_PF) ---\n");
  std::printf("  %6s %4s %4s | %8s %7s | %7s %6s %7s %8s %8s\n", "mgroup", "cg", "fsh", "total",
              "TFLOPS", "shared", "group", "quantx", "w13_ms", "w2_ms");
  for (const auto& sw : res.moe_sweep) {
    std::printf("  %6d %4d %4d | %8.3f %7.1f | %7.3f %6.3f %7.3f %8.3f %8.3f\n", sw.mgroup, sw.cg,
                sw.fused_sh, sw.ms, sw.tflops, sw.shared_ms, sw.group_ms, sw.quant_x_ms, sw.w13_ms,
                sw.w2_ms);
  }
  std::printf("  Wave E Prefill OEA (cg=4, thresh=0.0 vs 0.78 min_k=3): base=%.3f ms -> "
              "pruned=%.3f ms (%.2fx, active=%.1f%%, x40L: %.1f -> %.1f ms)\n",
              res.moe_oea_base_ms, res.moe_oea_pruned_ms,
              res.moe_oea_base_ms / std::max(1e-9, res.moe_oea_pruned_ms),
              res.moe_oea_active_frac * 100.0, res.moe_oea_base_ms * 40.0,
              res.moe_oea_pruned_ms * 40.0);
  std::printf("  SQNR (R=256): vs Pair=%.2f dB (cos=%.6f) | vs Exact=%.2f dB (cos=%.5f) [%s]\n",
              res.moe_sqnr_vs_pair, res.moe_cos_vs_pair, res.moe_sqnr_vs_exact,
              res.moe_cos_vs_exact, res.moe_ok ? "PASS" : "FAIL");
}

void run_suite_sa(int warmup, int iters, SweepResults& res) {
  using namespace bf::dsv41;
  constexpr int HL = 16, HD = 512, RD = 64, WIN = 128;
  const float scale = 1.0f / std::sqrt(static_cast<float>(HD));

  // 1. Automatic CPU-reference SQNR check (rows=16, n_idx=64)
  {
    DevicePool cpool;
    constexpr int rows = 16, n_idx = 64, n_comp = 128, wsrc_rows = 160;
    constexpr int64_t wlo = 64, pos0 = 200;
    std::mt19937 rng(7777);
    std::uniform_real_distribution<float> uf(-0.6f, 0.6f);
    std::uniform_int_distribution<int> u8(0, 255), usc(0x10, 0x3C);

    std::vector<__nv_bfloat16> hQ(rows * HL * HD), hWsrc(wsrc_rows * HD);
    for (auto& v : hQ) v = f2bf(uf(rng));
    for (auto& v : hWsrc) v = f2bf(uf(rng));
    std::vector<float> hSink(HL);
    for (int h = 0; h < HL; ++h) hSink[h] = -1.2f + 0.2f * static_cast<float>(h);
    std::vector<int64_t> hPos(rows), hIdx(rows * n_idx), hWlo(1, wlo);
    for (int r = 0; r < rows; ++r) {
      hPos[r] = pos0 + r;
      for (int c = 0; c < n_idx; ++c) {
        hIdx[r * n_idx + c] = ((r + c) % 11 == 0) ? -1 : ((r * 13 + c * 5) % n_comp);
      }
    }
    std::vector<uint8_t> hCC(n_comp * 256), hCS(n_comp * 32);
    for (auto& b : hCC) b = static_cast<uint8_t>(u8(rng));
    for (auto& b : hCS) b = static_cast<uint8_t>(usc(rng));
    const int max_pos = static_cast<int>(pos0 + rows + 16);
    std::vector<float> hCos(max_pos * (RD / 2)), hSin(max_pos * (RD / 2));
    for (int p = 0; p < max_pos; ++p) {
      for (int k = 0; k < RD / 2; ++k) {
        const double inv_freq = std::pow(10000.0, -2.0 * static_cast<double>(k) / RD);
        const double ang = static_cast<double>(p) * inv_freq;
        hCos[p * (RD / 2) + k] = static_cast<float>(std::cos(ang));
        hSin[p * (RD / 2) + k] = static_cast<float>(std::sin(ang));
      }
    }

    // Exact CPU reference
    std::vector<float> ref(rows * HL * HD, 0.0f);
    for (int r = 0; r < rows; ++r) {
      const int64_t qp = hPos[r];
      const int64_t ks = std::max(wlo, qp - (WIN - 1));
      std::vector<std::vector<float>> keys;
      for (int64_t kp = ks; kp <= qp; ++kp) {
        const int64_t sr = kp - wlo;
        if (sr < 0 || sr >= wsrc_rows) continue;
        std::vector<float> kv(HD);
        for (int d = 0; d < HD; ++d) kv[d] = bf2f(hWsrc[sr * HD + d]);
        keys.push_back(std::move(kv));
      }
      for (int ci = 0; ci < n_idx; ++ci) {
        const int64_t cidx = hIdx[r * n_idx + ci];
        if (cidx < 0) continue;
        std::vector<float> kv(HD);
        for (int d = 0; d < 256; ++d) {
          const uint8_t b = hCC[cidx * 256 + d];
          const float slo = host_e4m3(hCS[cidx * 32 + (d >> 4)]);
          const float shi = host_e4m3(hCS[cidx * 32 + 16 + (d >> 4)]);
          kv[d] = host_e2m1(b & 15u) * slo;
          kv[256 + d] = host_e2m1((b >> 4) & 15u) * shi;
        }
        keys.push_back(std::move(kv));
      }
      for (int h = 0; h < HL; ++h) {
        std::vector<float> scores(keys.size());
        float mx = hSink[h];
        for (size_t j = 0; j < keys.size(); ++j) {
          double dot = 0.0;
          for (int d = 0; d < HD; ++d)
            dot += static_cast<double>(bf2f(hQ[(r * HL + h) * HD + d])) * keys[j][d];
          scores[j] = static_cast<float>(dot) * scale;
          mx = std::max(mx, scores[j]);
        }
        double denom = std::exp(static_cast<double>(hSink[h] - mx));
        std::vector<double> acc(HD, 0.0);
        for (size_t j = 0; j < keys.size(); ++j) {
          const double p = std::exp(static_cast<double>(scores[j] - mx));
          denom += p;
          for (int d = 0; d < HD; ++d) acc[d] += p * keys[j][d];
        }
        const double inv = 1.0 / denom;
        std::vector<float> out_h(HD);
        for (int d = 0; d < HD; ++d) out_h[d] = static_cast<float>(acc[d] * inv);
        // Fused inverse RoPE on trailing rd=64 dims (448..511), interleaved (2*k, 2*k+1)
        const int roff = HD - RD;
        for (int k = 0; k < RD / 2; ++k) {
          const float c = hCos[qp * (RD / 2) + k];
          const float s = -hSin[qp * (RD / 2) + k];
          const float a = out_h[roff + 2 * k];
          const float b = out_h[roff + 2 * k + 1];
          out_h[roff + 2 * k] = a * c - b * s;
          out_h[roff + 2 * k + 1] = b * c + a * s;
        }
        for (int d = 0; d < HD; ++d) ref[(r * HL + h) * HD + d] = out_h[d];
      }
    }

    const uint64_t dQ = cpool.upload(hQ);
    const uint64_t dWsrc = cpool.upload(hWsrc);
    const uint64_t dWlo = cpool.upload(hWlo);
    const uint64_t dCC = cpool.upload(hCC);
    const uint64_t dCS = cpool.upload(hCS);
    const uint64_t dIdx = cpool.upload(hIdx);
    const uint64_t dPos = cpool.upload(hPos);
    const uint64_t dSink = cpool.upload(hSink);
    const uint64_t dCos = cpool.upload(hCos);
    const uint64_t dSin = cpool.upload(hSin);
    const uint64_t dOut = cpool.alloc(rows * HL * HD * 2);

    const int rc = launch_dsv41_sparse_attn_prefill_sm120(
        dQ, dWsrc, dWlo, dCC, dCS, dIdx, dPos, dSink, dCos, dSin, dOut, scale, rows, HL, wsrc_rows,
        n_idx, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<__nv_bfloat16> hOut(rows * HL * HD);
    CUDA_CHECK(cudaMemcpy(hOut.data(), reinterpret_cast<void*>(dOut), hOut.size() * 2,
                          cudaMemcpyDeviceToHost));
    std::vector<float> got(rows * HL * HD);
    bool fin = (rc == 0);
    for (size_t i = 0; i < got.size(); ++i) {
      got[i] = bf2f(hOut[i]);
      if (!std::isfinite(got[i])) fin = false;
    }
    float ma = 0.0f;
    res.sa_sqnr = sqnr_db(ref, got, ma);
    res.sa_cos = cosine_sim(ref, got);
    res.sa_ok = fin && res.sa_sqnr >= 45.0 && res.sa_cos >= 0.9999;
    if (!res.sa_ok) res.all_ok = false;
  }

  // 2. Full R=4096 and R=16384 benchmarks
  DevicePool pool;
  constexpr int maxR = 16384, maxIdx = 512, n_comp = 16384;
  constexpr int wsrc_rows = maxR + WIN;
  const uint64_t dQ = pool.alloc(static_cast<size_t>(maxR) * HL * HD * 2);
  const uint64_t dOut = pool.alloc(static_cast<size_t>(maxR) * HL * HD * 2);
  const uint64_t dWsrc = pool.alloc(static_cast<size_t>(wsrc_rows) * HD * 2);
  const uint64_t dCC = pool.alloc(static_cast<size_t>(n_comp) * 256);
  const uint64_t dCS = pool.alloc(static_cast<size_t>(n_comp) * 32);
  fill_bf16(dQ, static_cast<size_t>(maxR) * HL * HD, 401u, 0.5f);
  fill_bf16(dWsrc, static_cast<size_t>(wsrc_rows) * HD, 402u, 0.5f);
  fill_u8(dCC, static_cast<size_t>(n_comp) * 256, 403u, 0);
  fill_u8(dCS, static_cast<size_t>(n_comp) * 32, 404u, 4);

  std::vector<int64_t> hWlo(1, 0);
  std::vector<int64_t> hPos(maxR);
  std::vector<int64_t> hIdx(static_cast<size_t>(maxR) * maxIdx);
  for (int r = 0; r < maxR; ++r) {
    hPos[r] = WIN + r;
    for (int c = 0; c < maxIdx; ++c) {
      hIdx[static_cast<size_t>(r) * maxIdx + c] = (r * 3 + c * 17) % n_comp;
    }
  }
  std::vector<float> hSink(HL, -1.0f);
  std::vector<float> hCos((wsrc_rows + 16) * (RD / 2), 1.0f);
  std::vector<float> hSin((wsrc_rows + 16) * (RD / 2), 0.0f);

  const uint64_t dWlo = pool.upload(hWlo);
  const uint64_t dPos = pool.upload(hPos);
  const uint64_t dIdx = pool.upload(hIdx);
  const uint64_t dSink = pool.upload(hSink);
  const uint64_t dCos = pool.upload(hCos);
  const uint64_t dSin = pool.upload(hSin);
  CUDA_CHECK(cudaDeviceSynchronize());

  res.sa_vram_gib = static_cast<double>(pool.total_bytes) / (1024.0 * 1024.0 * 1024.0);
  res.has_sa = true;

  std::printf("\n=== SUITE: sa (H=%d, HD=%d, RD=%d, WIN=%d, pool=%.2f GiB) ===\n", HL, HD, RD, WIN,
              res.sa_vram_gib);
  std::printf("  %-22s %9s %10s %12s\n", "Case", "ms/layer", "eff GB/s", "proj x40 ms");

  const std::pair<int, int> cases[] = {{4096, 0}, {4096, 512}, {16384, 0}, {16384, 512}};
  for (auto [rows, n_idx] : cases) {
    const double ms = bench_ms(warmup, iters, [&]() {
      const int rc = launch_dsv41_sparse_attn_prefill_sm120(
          dQ, dWsrc, dWlo, dCC, dCS, dIdx, dPos, dSink, dCos, dSin, dOut, scale, rows, HL,
          wsrc_rows, n_idx, nullptr);
      if (rc != 0) {
        std::fprintf(stderr, "FAIL: sparse_attn rc=%d\n", rc);
        std::exit(1);
      }
    });
    // Effective traffic: Q read + Out write + window KV reads + compressed FP4 KV reads + idx reads
    const double bytes =
        static_cast<double>(rows) * (HL * HD * 4.0 + static_cast<double>(n_idx) * (256.0 + 32.0 + 8.0)) +
        static_cast<double>(rows + WIN) * HD * 2.0;
    const double gbs = bytes / (ms * 1e6);
    const double proj40 = ms * 40.0;
    res.sa_rows.push_back({rows, n_idx, ms, gbs, proj40});
    char label[64];
    std::snprintf(label, sizeof(label), "R=%d n_idx=%d", rows, n_idx);
    std::printf("  %-22s %9.3f %10.1f %12.1f\n", label, ms, gbs, proj40);
  }
  std::printf("  SQNR (rows=16 n_idx=64): %.2f dB (cos=%.6f) [%s]\n", res.sa_sqnr, res.sa_cos,
              res.sa_ok ? "PASS" : "FAIL");

  // Wave 2B A/B: SA_WIN_MQ4=0 vs 1 on sliding-window-only (n_idx=0, R=16384)
  {
    EnvGuard g_mq4("BLACKFOLD_DSV41_SA_WIN_MQ4");
    g_mq4.set("0");
    res.sa_win_16k_mq1_ms = bench_ms(warmup, iters, [&]() {
      launch_dsv41_sparse_attn_prefill_sm120(dQ, dWsrc, dWlo, dCC, dCS, dIdx, dPos, dSink, dCos,
                                             dSin, dOut, scale, 16384, HL, wsrc_rows, 0, nullptr);
    });
    g_mq4.set("1");
    res.sa_win_16k_mq4_ms = bench_ms(warmup, iters, [&]() {
      launch_dsv41_sparse_attn_prefill_sm120(dQ, dWsrc, dWlo, dCC, dCS, dIdx, dPos, dSink, dCos,
                                             dSin, dOut, scale, 16384, HL, wsrc_rows, 0, nullptr);
    });
    std::printf(
        "  Wave 2B SA_WIN_MQ4 (R=16384 n_idx=0): mq1=%.3f ms -> mq4=%.3f ms (%.2fx, %+.3f ms/L, "
        "x20L: %+.1f ms)\n",
        res.sa_win_16k_mq1_ms, res.sa_win_16k_mq4_ms,
        res.sa_win_16k_mq1_ms / std::max(1e-9, res.sa_win_16k_mq4_ms),
        res.sa_win_16k_mq4_ms - res.sa_win_16k_mq1_ms,
        (res.sa_win_16k_mq4_ms - res.sa_win_16k_mq1_ms) * 20.0);
  }
}

void run_suite_dense(int warmup, int iters, SweepResults& res) {
  using namespace bf::dsv41;
  constexpr int M = 16384;
  DevicePool pool;
  Dsv41NativeKernels nk;
  std::string err;
  if (!nk.init(err)) {
    std::fprintf(stderr, "FAIL: nk.init: %s\n", err.c_str());
    std::exit(1);
  }

  Dsv41Linear wq_a = make_linear(pool, 1280, 5120, 501u, true, false, err);
  Dsv41Linear wkv = make_linear(pool, 512, 5120, 502u, true, false, err);
  Dsv41Linear wq_b = make_linear(pool, 8192, 1280, 503u, true, false, err);
  Dsv41Linear wo_a0 = make_linear(pool, 1024, 4096, 504u, true, false, err);
  Dsv41Linear wo_a1 = make_linear(pool, 1024, 4096, 505u, true, false, err);
  Dsv41Linear wo_b = make_linear(pool, 5120, 2048, 506u, true, false, err);

  const uint64_t dX = pool.alloc(static_cast<size_t>(M) * 5120 * 2);
  const uint64_t dY = pool.alloc(static_cast<size_t>(M) * 8192 * 2);
  fill_bf16(dX, static_cast<size_t>(M) * 5120, 510u, 0.5f);
  CUDA_CHECK(cudaDeviceSynchronize());

  EnvGuard g_pf4("BLACKFOLD_DSV41_PREFILL_DENSE_FP4");
  g_pf4.set("1");

  // SQNR check on M=256 slice of wo_b (5120x2048) vs exact
  {
    constexpr int Mc = 256;
    const uint64_t dYf = pool.alloc(static_cast<size_t>(Mc) * 5120 * 4);
    const uint64_t dYref = pool.alloc(static_cast<size_t>(Mc) * 5120 * 4);
    const uint64_t dWs = pool.alloc(static_cast<size_t>(5120) * 2048 * 2);
    if (!nk.linear(nullptr, wo_b, dX, 2048, dYf, 5120, Exl3DType::F32, Mc, dWs, nullptr, err)) {
      std::fprintf(stderr, "FAIL: dense SQNR H32 failed: %s\n", err.c_str());
      std::exit(1);
    }
    Dsv41NativeKernels::set_force_exact_moe(true);
    if (!nk.linear(nullptr, wo_b, dX, 2048, dYref, 5120, Exl3DType::F32, Mc, dWs, nullptr, err)) {
      Dsv41NativeKernels::set_force_exact_moe(false);
      std::fprintf(stderr, "FAIL: dense SQNR exact failed: %s\n", err.c_str());
      std::exit(1);
    }
    Dsv41NativeKernels::set_force_exact_moe(false);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> got(Mc * 5120), ref(Mc * 5120);
    CUDA_CHECK(cudaMemcpy(got.data(), reinterpret_cast<void*>(dYf), got.size() * 4,
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(ref.data(), reinterpret_cast<void*>(dYref), ref.size() * 4,
                          cudaMemcpyDeviceToHost));
    float ma = 0.0f;
    res.dense_sqnr = sqnr_db(ref, got, ma);
    res.dense_cos = cosine_sim(ref, got);
    res.dense_ok = res.dense_sqnr >= 14.0 && res.dense_cos >= 0.98;
    if (!res.dense_ok) res.all_ok = false;
  }

  auto time_lin = [&](const char* name, const Dsv41Linear& l, bool reuse_x) -> double {
    const double ms = bench_ms(warmup, iters, [&]() {
      if (!nk.linear(nullptr, l, dX, l.k, dY, l.n, Exl3DType::BF16, M, 0, nullptr, err, reuse_x)) {
        std::fprintf(stderr, "FAIL: dense linear %s: %s\n", name, err.c_str());
        std::exit(1);
      }
    });
    const double tf = 2.0 * static_cast<double>(M) * l.n * l.k / (ms * 1e9);
    res.dense_rows.push_back({name, M, static_cast<int>(l.n), static_cast<int>(l.k), 1, ms, tf});
    return ms;
  };

  const double ms_wqa = time_lin("wq_a (1280x5120)", wq_a, false);
  // In engine prefill, wkv reuses the H32 quantized X from wq_a (same input X[M, 5120])
  const double ms_wkv = time_lin("wkv (512x5120 reuse)", wkv, true);
  const double ms_wqb = time_lin("wq_b (8192x1280)", wq_b, false);
  const double ms_woa = bench_ms(warmup, iters, [&]() {
    if (!nk.linear(nullptr, wo_a0, dX, 4096, dY, 1024, Exl3DType::BF16, M, 0, nullptr, err, false) ||
        !nk.linear(nullptr, wo_a1, dX, 4096, dY, 1024, Exl3DType::BF16, M, 0, nullptr, err, false)) {
      std::fprintf(stderr, "FAIL: dense wo_a: %s\n", err.c_str());
      std::exit(1);
    }
  });
  const double tf_woa = 2.0 * 2.0 * static_cast<double>(M) * 1024.0 * 4096.0 / (ms_woa * 1e9);
  res.dense_rows.push_back({"wo_a (2x 1024x4096)", M, 1024, 4096, 2, ms_woa, tf_woa});
  const double ms_wob = time_lin("wo_b (5120x2048)", wo_b, false);

  res.dense_attn_in_ms = ms_wqa + ms_wkv + ms_wqb;
  res.dense_attn_out_ms = ms_woa + ms_wob;
  res.dense_total_ms = res.dense_attn_in_ms + res.dense_attn_out_ms;
  res.dense_vram_gib = static_cast<double>(pool.total_bytes) / (1024.0 * 1024.0 * 1024.0);
  res.has_dense = true;

  std::printf("\n=== SUITE: dense (R=%d, H32-MXFP4, pool=%.2f GiB) ===\n", M, res.dense_vram_gib);
  std::printf("  %-24s %9s %10s %10s\n", "Matrix", "ms/layer", "TFLOPS", "x40L ms");
  for (const auto& dr : res.dense_rows) {
    std::printf("  %-24s %9.3f %10.1f %10.1f\n", dr.name.c_str(), dr.ms, dr.tflops, dr.ms * 40.0);
  }
  std::printf("  attn_in  sum (wq_a+wkv+wq_b) : %.3f ms/layer (x40L: %.1f ms)\n",
              res.dense_attn_in_ms, res.dense_attn_in_ms * 40.0);
  std::printf("  attn_out sum (2*wo_a+wo_b)   : %.3f ms/layer (x40L: %.1f ms)\n",
              res.dense_attn_out_ms, res.dense_attn_out_ms * 40.0);
  std::printf("  dense total                  : %.3f ms/layer (x40L: %.1f ms)\n",
              res.dense_total_ms, res.dense_total_ms * 40.0);
  std::printf("  SQNR (wo_b M=256 vs exact)   : %.2f dB (cos=%.5f) [%s]\n", res.dense_sqnr,
              res.dense_cos, res.dense_ok ? "PASS" : "FAIL");
}

void run_suite_decode(int warmup, int iters, SweepResults& res) {
  using namespace bf::dsv41;
  constexpr int E = 384, H = 5120, W = 576, top_k = 6, slots = top_k + 1;
  constexpr int maxR = 48;
  constexpr float swiglu_limit = 10.0f;

  DevicePool pool;
  Dsv41NativeKernels nk;
  std::string err;
  if (!nk.init(err) || !nk.reserve(maxR, top_k, E, W, H, err)) {
    std::fprintf(stderr, "FAIL: decode nk init/reserve: %s\n", err.c_str());
    std::exit(1);
  }

  Dsv41Experts ex{};
  ex.is_native = true;
  ex.count = E + 1;
  ex.dims = H;
  ex.width = W;
  const size_t w13_bytes = static_cast<size_t>(E) * W * (H / 2);
  const size_t s13_bytes = static_cast<size_t>(E) * W * (H / 32);
  const size_t w2_bytes = static_cast<size_t>(E) * H * (W / 2);
  const size_t s2_bytes = static_cast<size_t>(E) * H * (W / 32);
  ex.mxfp4_w1 = pool.alloc(w13_bytes);
  ex.mxfp4_s1 = pool.alloc(s13_bytes);
  ex.mxfp4_w3 = pool.alloc(w13_bytes);
  ex.mxfp4_s3 = pool.alloc(s13_bytes);
  ex.mxfp4_w2 = pool.alloc(w2_bytes);
  ex.mxfp4_s2 = pool.alloc(s2_bytes);
  fill_u8(ex.mxfp4_w1, w13_bytes, 601u, 0);
  fill_u8(ex.mxfp4_s1, s13_bytes, 602u, 2);
  fill_u8(ex.mxfp4_w3, w13_bytes, 603u, 0);
  fill_u8(ex.mxfp4_s3, s13_bytes, 604u, 2);
  fill_u8(ex.mxfp4_w2, w2_bytes, 605u, 0);
  fill_u8(ex.mxfp4_s2, s2_bytes, 606u, 2);

  // Decode-dense 4.5-bpw FP16-scale MXFP4 on shared expert + wq_a, wq_b, wo_a(x2), wo_b
  ex.sh_w1 = make_linear(pool, W, H, 611u, false, true, err);
  ex.sh_w3 = make_linear(pool, W, H, 612u, false, true, err);
  ex.sh_w2 = make_linear(pool, H, W, 613u, false, true, err);
  Dsv41Linear wq_a = make_linear(pool, 1280, 5120, 621u, false, true, err);
  Dsv41Linear wq_b = make_linear(pool, 8192, 1280, 622u, false, true, err);
  Dsv41Linear wo_a0 = make_linear(pool, 1024, 4096, 623u, false, true, err);
  Dsv41Linear wo_a1 = make_linear(pool, 1024, 4096, 624u, false, true, err);
  Dsv41Linear wo_b = make_linear(pool, 5120, 2048, 625u, false, true, err);

  const uint64_t dX = pool.alloc(static_cast<size_t>(maxR) * H * 2);
  const uint64_t dY = pool.alloc(static_cast<size_t>(maxR) * 8192 * 4);
  const uint64_t dOut = pool.alloc(static_cast<size_t>(maxR) * H * 4);
  const uint64_t dOutRef = pool.alloc(static_cast<size_t>(maxR) * H * 4);
  const uint64_t dScratch = pool.alloc(static_cast<size_t>(maxR) * slots * W * 2);
  fill_bf16(dX, static_cast<size_t>(maxR) * H, 630u, 0.5f);

  std::vector<int32_t> hPick(static_cast<size_t>(maxR) * slots);
  std::vector<float> hWts(static_cast<size_t>(maxR) * slots);
  std::mt19937 rng(9090);
  std::uniform_int_distribution<int> ue(0, E - 1);
  for (int r = 0; r < maxR; ++r) {
    int used[top_k];
    float sum = 0.0f;
    for (int s = 0; s < top_k; ++s) {
      int e = (r * 13 + s * 47 + ue(rng)) % E;
      for (int j = 0; j < s; ++j) {
        if (used[j] == e) {
          e = (e + 1) % E;
          j = -1;
        }
      }
      used[s] = e;
      hPick[static_cast<size_t>(r) * slots + s] = e;
      const float w = 0.28f - 0.03f * static_cast<float>(s);
      hWts[static_cast<size_t>(r) * slots + s] = w;
      sum += w;
    }
    for (int s = 0; s < top_k; ++s) hWts[static_cast<size_t>(r) * slots + s] /= sum;
    hPick[static_cast<size_t>(r) * slots + top_k] = E;
    hWts[static_cast<size_t>(r) * slots + top_k] = 1.0f;
  }
  const uint64_t dPick = pool.upload(hPick);
  const uint64_t dWts = pool.upload(hWts);

  // Also build a realistic skewed/clustered routing table (hot experts with 4..16 tokens,
  // representative of real C4/C8 code/prose + DSpark multi-token verify!)
  std::vector<int32_t> hPickSkew(static_cast<size_t>(maxR) * slots);
  for (int r = 0; r < maxR; ++r) {
    int used[top_k];
    for (int s = 0; s < top_k; ++s) {
      // 4 hot slots draw from a 16-expert cluster, 2 cold slots draw from [0..E-1]
      int e = (s < 4) ? ((r / 6) * 3 + s * 3 + (r % 3)) % 24 : ((r * 13 + s * 47) % E);
      for (int j = 0; j < s; ++j) {
        if (used[j] == e) {
          e = (e + 1) % E;
          j = -1;
        }
      }
      used[s] = e;
      hPickSkew[static_cast<size_t>(r) * slots + s] = e;
    }
    hPickSkew[static_cast<size_t>(r) * slots + top_k] = E;
  }
  const uint64_t dPickSkew = pool.upload(hPickSkew);
  CUDA_CHECK(cudaDeviceSynchronize());

  Dsv41Experts ex_routed_only = ex;
  ex_routed_only.sh_w1 = Dsv41Linear{};
  ex_routed_only.sh_w3 = Dsv41Linear{};
  ex_routed_only.sh_w2 = Dsv41Linear{};

  // SQNR check on R=16 decode experts vs exact
  {
    constexpr int Rc = 16;
    if (!nk.experts(nullptr, ex, dX, H, dPick, dWts, dOut, dScratch, Rc, slots, swiglu_limit, err,
                    0, false)) {
      std::fprintf(stderr, "FAIL: decode SQNR fast: %s\n", err.c_str());
      std::exit(1);
    }
    Dsv41NativeKernels::set_force_exact_moe(true);
    if (!nk.experts(nullptr, ex, dX, H, dPick, dWts, dOutRef, dScratch, Rc, slots, swiglu_limit,
                    err, 0, false)) {
      Dsv41NativeKernels::set_force_exact_moe(false);
      std::fprintf(stderr, "FAIL: decode SQNR exact: %s\n", err.c_str());
      std::exit(1);
    }
    Dsv41NativeKernels::set_force_exact_moe(false);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> got(Rc * H), ref(Rc * H);
    CUDA_CHECK(cudaMemcpy(got.data(), reinterpret_cast<void*>(dOut), got.size() * 4,
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(ref.data(), reinterpret_cast<void*>(dOutRef), ref.size() * 4,
                          cudaMemcpyDeviceToHost));
    float ma = 0.0f;
    res.decode_sqnr = sqnr_db(ref, got, ma);
    res.decode_cos = cosine_sim(ref, got);
    res.decode_ok = res.decode_sqnr >= 20.0 && res.decode_cos >= 0.995;
    if (!res.decode_ok) res.all_ok = false;
  }

  res.decode_vram_gib = static_cast<double>(pool.total_bytes) / (1024.0 * 1024.0 * 1024.0);
  res.has_decode = true;

  auto run_dense_5 = [&](int r) {
    if (!nk.linear(nullptr, wq_a, dX, 5120, dY, 1280, Exl3DType::BF16, r, 0, nullptr, err) ||
        !nk.linear(nullptr, wq_b, dX, 1280, dY, 8192, Exl3DType::BF16, r, 0, nullptr, err) ||
        !nk.linear(nullptr, wo_a0, dX, 4096, dY, 1024, Exl3DType::BF16, r, 0, nullptr, err) ||
        !nk.linear(nullptr, wo_a1, dX, 4096, dY, 1024, Exl3DType::BF16, r, 0, nullptr, err) ||
        !nk.linear(nullptr, wo_b, dX, 2048, dY, 5120, Exl3DType::BF16, r, 0, nullptr, err)) {
      std::fprintf(stderr, "FAIL: decode dense R=%d: %s\n", r, err.c_str());
      std::exit(1);
    }
  };

  std::printf("\n=== SUITE: decode (C4/C8 Batched Decode R=4..48, E=%d, pool=%.2f GiB) ===\n", E,
              res.decode_vram_gib);
  std::printf("  %4s %10s %10s %10s %10s %10s %10s %13s\n", "R", "routed_ms", "shared_ms",
              "experts_ms", "dense_ms", "total_ms", "x40L_ms", "tok/s (1L)");

  const int r_list[] = {4, 8, 12, 16, 20, 24, 32, 48};
  for (int r : r_list) {
    const double rt_ms = bench_ms(warmup, iters, [&]() {
      if (!nk.experts(nullptr, ex_routed_only, dX, H, dPick, dWts, dOut, dScratch, r, slots,
                      swiglu_limit, err, 0, false)) {
        std::fprintf(stderr, "FAIL: decode routed R=%d: %s\n", r, err.c_str());
        std::exit(1);
      }
    });
    const double exp_ms = bench_ms(warmup, iters, [&]() {
      if (!nk.experts(nullptr, ex, dX, H, dPick, dWts, dOut, dScratch, r, slots, swiglu_limit, err,
                      0, false)) {
        std::fprintf(stderr, "FAIL: decode experts R=%d: %s\n", r, err.c_str());
        std::exit(1);
      }
    });
    const double sh_ms = std::max(0.0, exp_ms - rt_ms);
    const double den_ms = bench_ms(warmup, iters, [&]() { run_dense_5(r); });
    const double tot_ms = exp_ms + den_ms;
    const double x40_ms = tot_ms * 40.0;
    const double tps_1l = static_cast<double>(r) * 1000.0 / tot_ms;
    res.decode_rows.push_back({r, rt_ms, sh_ms, exp_ms, den_ms, tot_ms, x40_ms, tps_1l});
    std::printf("  %4d %10.3f %10.3f %10.3f %10.3f %10.3f %10.2f %13.1f\n", r, rt_ms, sh_ms,
                exp_ms, den_ms, tot_ms, x40_ms, tps_1l);
  }
  std::printf("  SQNR (experts R=16 vs exact): %.2f dB (cos=%.6f) [%s]\n", res.decode_sqnr,
              res.decode_cos, res.decode_ok ? "PASS" : "FAIL");

  // Wave 1 Parameter Sweep: DEC_DENSE_TC={0,1} (with MIN_M=4) & TC_MOE_MIN_R={8,12,16,24,32,64}
  {
    EnvGuard g_dtc("BLACKFOLD_DSV41_DEC_DENSE_TC");
    EnvGuard g_dmin("BLACKFOLD_DSV41_DEC_DENSE_TC_MIN_M");
    EnvGuard g_tcm("BLACKFOLD_DSV41_TC_MOE_MIN_R");

    std::printf("\n  --- Wave 1 Decode-Dense TC Sweep (DEC_DENSE_TC=0 vs 1, MIN_M=4) ---\n");
    std::printf("  %4s %12s %12s %10s\n", "R", "dense_TC=0", "dense_TC=1", "speedup");
    g_dmin.set("4");
    for (int r : r_list) {
      g_dtc.set("0");
      const double d0 = bench_ms(warmup, iters, [&]() { run_dense_5(r); });
      g_dtc.set("1");
      const double d1 = bench_ms(warmup, iters, [&]() { run_dense_5(r); });
      res.decode_sweep.push_back({"dense_tc0", r, d0});
      res.decode_sweep.push_back({"dense_tc1", r, d1});
      std::printf("  %4d %12.3f %12.3f %9.2fx\n", r, d0, d1, d0 / std::max(1e-9, d1));
    }

    std::printf("\n  --- Wave 1 Routed MoE TC Sweep (TC_MOE_MIN_R=64 scalar vs BM=16 TC, uniform & skewed) ---\n");
    std::printf("  %4s %12s %12s %9s | %12s %12s %9s\n", "R", "unif_scal", "unif_TC16", "speedup",
                "skew_scal", "skew_TC16", "speedup");
    const int r_moe_sweep[] = {8, 12, 16, 24, 32, 48};
    for (int r : r_moe_sweep) {
      g_tcm.set("64");
      const double u0 = bench_ms(warmup, iters, [&]() {
        nk.experts(nullptr, ex_routed_only, dX, H, dPick, dWts, dOut, dScratch, r, slots,
                   swiglu_limit, err, 0, false);
      });
      const double s0 = bench_ms(warmup, iters, [&]() {
        nk.experts(nullptr, ex_routed_only, dX, H, dPickSkew, dWts, dOut, dScratch, r, slots,
                   swiglu_limit, err, 0, false);
      });
      g_tcm.set("8");
      const double u1 = bench_ms(warmup, iters, [&]() {
        nk.experts(nullptr, ex_routed_only, dX, H, dPick, dWts, dOut, dScratch, r, slots,
                   swiglu_limit, err, 0, false);
      });
      const double s1 = bench_ms(warmup, iters, [&]() {
        nk.experts(nullptr, ex_routed_only, dX, H, dPickSkew, dWts, dOut, dScratch, r, slots,
                   swiglu_limit, err, 0, false);
      });
      res.decode_sweep.push_back({"unif_scal", r, u0});
      res.decode_sweep.push_back({"unif_tc16", r, u1});
      res.decode_sweep.push_back({"skew_scal", r, s0});
      res.decode_sweep.push_back({"skew_tc16", r, s1});
      std::printf("  %4d %12.3f %12.3f %8.2fx | %12.3f %12.3f %8.2fx\n", r, u0, u1,
                  u0 / std::max(1e-9, u1), s0, s1, s0 / std::max(1e-9, s1));
    }
  }
}

void run_suite_hc(int warmup, int iters, SweepResults& res) {
  using namespace bf::dsv41;
  constexpr size_t R = 16384, D = 5120, HC = 4;

  DevicePool pool;
  const uint64_t dHIn = pool.alloc(R * HC * D * 2);
  const uint64_t dHOut = pool.alloc(R * HC * D * 2);
  const uint64_t dPosted = pool.alloc(R * D * 2);
  const uint64_t dWhc = pool.alloc(24 * HC * D * 2);
  const uint64_t dScale = pool.alloc(3 * 4);
  const uint64_t dBase = pool.alloc(24 * 4);
  const uint64_t dPreIn = pool.alloc(R * 4 * 4);
  const uint64_t dPostIn = pool.alloc(R * 4 * 4);
  const uint64_t dCombIn = pool.alloc(R * 16 * 4);
  const uint64_t dNormW = pool.alloc(D * 2);
  const uint64_t dXOut = pool.alloc(R * D * 2);
  const uint64_t dPreOut = pool.alloc(R * 4 * 4);
  const uint64_t dPostOut = pool.alloc(R * 4 * 4);
  const uint64_t dCombOut = pool.alloc(R * 16 * 4);
  const uint64_t dWs = pool.alloc(R * 32 * 4);
  const uint64_t dH32Q = pool.alloc(R * (D >> 1));
  const uint64_t dH32S = pool.alloc(R * (D >> 5));
  const uint64_t dRawQ = pool.alloc(R * (D >> 1));
  const uint64_t dRawS = pool.alloc(R * (D >> 5));

  fill_bf16(dHIn, R * HC * D, 801u, 0.5f);
  fill_bf16(dPosted, R * D, 802u, 0.5f);
  fill_bf16(dWhc, 24 * HC * D, 803u, 0.25f);
  fill_bf16(dNormW, D, 804u, 1.0f);
  fill_f32(dScale, 3, 805u, 0.05f, 0.10f);
  fill_f32(dBase, 24, 806u, -0.1f, 0.1f);
  fill_f32(dPreIn, R * 4, 807u, 0.2f, 0.5f);
  fill_f32(dPostIn, R * 4, 808u, 0.4f, 0.8f);
  fill_f32(dCombIn, R * 16, 809u, 0.1f, 0.35f);
  CUDA_CHECK(cudaDeviceSynchronize());

  std::string err;
  const double ms = bench_ms(warmup, iters, [&]() {
    const int rc = launch_hc_fused_pre_tc(dHIn, dHOut, true, dPosted, dWhc, dScale, dBase, dPreIn,
                                          dPostIn, dCombIn, dNormW, dXOut, dPreOut, dPostOut,
                                          dCombOut, dWs, R, D, 4, 1e-6f, 1e-6f, nullptr, true);
    if (rc != 0) {
      std::fprintf(stderr, "FAIL: launch_hc_fused_pre_tc rc=%d\n", rc);
      std::exit(1);
    }
  });
  const double ms_sep_h32 = bench_ms(warmup, iters, [&]() {
    launch_hc_fused_pre_tc(dHIn, dHOut, true, dPosted, dWhc, dScale, dBase, dPreIn, dPostIn,
                           dCombIn, dNormW, dXOut, dPreOut, dPostOut, dCombOut, dWs, R, D, 4,
                           1e-6f, 1e-6f, nullptr, true);
    Dsv41NativeKernels::quantize_bf16_to_mxfp4_h32(nullptr, dXOut, D, dH32Q, dH32S, R, D, err);
  });
  const double ms_fused_h32 = bench_ms(warmup, iters, [&]() {
    const int rc = launch_hc_fused_pre_tc(
        dHIn, dHOut, true, dPosted, dWhc, dScale, dBase, dPreIn, dPostIn, dCombIn, dNormW, dXOut,
        dPreOut, dPostOut, dCombOut, dWs, R, D, 4, 1e-6f, 1e-6f, nullptr, true,
        reinterpret_cast<uint32_t*>(dH32Q), reinterpret_cast<uint8_t*>(dH32S), nullptr, nullptr);
    if (rc != 0) {
      std::fprintf(stderr, "FAIL: launch_hc_fused_pre_tc(h32) rc=%d\n", rc);
      std::exit(1);
    }
  });
  const double ms_sep_dual = bench_ms(warmup, iters, [&]() {
    launch_hc_fused_pre_tc(dHIn, dHOut, true, dPosted, dWhc, dScale, dBase, dPreIn, dPostIn,
                           dCombIn, dNormW, dXOut, dPreOut, dPostOut, dCombOut, dWs, R, D, 4,
                           1e-6f, 1e-6f, nullptr, true);
    Dsv41NativeKernels::quantize_bf16_to_mxfp4_dual(nullptr, dXOut, D, dRawQ, dRawS, dH32Q, dH32S,
                                                    R, D, err);
  });
  const double ms_fused_dual = bench_ms(warmup, iters, [&]() {
    const int rc = launch_hc_fused_pre_tc(
        dHIn, dHOut, true, dPosted, dWhc, dScale, dBase, dPreIn, dPostIn, dCombIn, dNormW, dXOut,
        dPreOut, dPostOut, dCombOut, dWs, R, D, 4, 1e-6f, 1e-6f, nullptr, true,
        reinterpret_cast<uint32_t*>(dH32Q), reinterpret_cast<uint8_t*>(dH32S),
        reinterpret_cast<uint32_t*>(dRawQ), reinterpret_cast<uint8_t*>(dRawS));
    if (rc != 0) {
      std::fprintf(stderr, "FAIL: launch_hc_fused_pre_tc(dual) rc=%d\n", rc);
      std::exit(1);
    }
  });

  // Sanity check finite & non-zero on first 4096 elements of dXOut
  std::vector<__nv_bfloat16> hChk(4096);
  CUDA_CHECK(cudaMemcpy(hChk.data(), reinterpret_cast<void*>(dXOut), hChk.size() * 2,
                        cudaMemcpyDeviceToHost));
  bool ok = true;
  double energy = 0.0;
  for (auto v : hChk) {
    const float f = bf2f(v);
    if (!std::isfinite(f)) ok = false;
    energy += static_cast<double>(f) * f;
  }
  res.hc_ok = ok && energy > 0.0;
  if (!res.hc_ok) res.all_ok = false;

  // Effective DRAM traffic: h_in(640MiB) + posted(160MiB) + h_out(640MiB) + x_out(160MiB) + coeffs
  const double bytes =
      static_cast<double>(R * HC * D * 4 + R * D * 4 + 24 * HC * D * 2 + R * 48 * 4);
  res.hc_ms = ms;
  res.hc_gbs = bytes / (ms * 1e6);
  res.hc_x80_ms = ms * 80.0;
  res.hc_sep_h32_ms = ms_sep_h32;
  res.hc_fused_h32_ms = ms_fused_h32;
  res.hc_sep_dual_ms = ms_sep_dual;
  res.hc_fused_dual_ms = ms_fused_dual;
  res.hc_vram_gib = static_cast<double>(pool.total_bytes) / (1024.0 * 1024.0 * 1024.0);
  res.has_hc = true;

  const double net_save_per_layer =
      (ms_sep_h32 - ms_fused_h32) + (ms_sep_dual - ms_fused_dual);
  std::printf("\n=== SUITE: hc (R=%zu, D=%zu, hc=%zu, posted_bf16=true, pool=%.2f GiB) ===\n", R, D,
              HC, res.hc_vram_gib);
  std::printf("  hc_fused_pre_tc: %.3f ms/call | eff %.1f GB/s | x80 calls (40L amix+fmix): %.1f ms "
              "[%s]\n",
              res.hc_ms, res.hc_gbs, res.hc_x80_ms, res.hc_ok ? "PASS" : "FAIL");
  std::printf("  Wave 2B amix (hc + h32) : sep=%.3f ms -> fused=%.3f ms (%.2fx, %+.3f ms/L)\n",
              ms_sep_h32, ms_fused_h32, ms_sep_h32 / std::max(1e-9, ms_fused_h32),
              ms_fused_h32 - ms_sep_h32);
  std::printf("  Wave 2B fmix (hc + dual): sep=%.3f ms -> fused=%.3f ms (%.2fx, %+.3f ms/L)\n",
              ms_sep_dual, ms_fused_dual, ms_sep_dual / std::max(1e-9, ms_fused_dual),
              ms_fused_dual - ms_sep_dual);
  std::printf("  Wave 2B net HC+Quant savings: %.3f ms/L (x40L: %.1f ms/16K)\n",
              net_save_per_layer, net_save_per_layer * 40.0);
}

std::string json_escape(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 4);
  for (char c : s) {
    if (c == '"' || c == '\\') out.push_back('\\');
    out.push_back(c);
  }
  return out;
}

void write_json(const std::string& path, const SweepResults& r) {
  std::ostringstream o;
  o << std::fixed << std::setprecision(4);
  o << "{\n";
  o << "  \"gpu\": \"" << json_escape(r.gpu_name) << "\",\n";
  o << "  \"sm\": \"" << r.sm_major << "." << r.sm_minor << "\",\n";
  o << "  \"warmup\": " << r.warmup << ",\n";
  o << "  \"iters\": " << r.iters << ",\n";
  o << "  \"all_ok\": " << (r.all_ok ? "true" : "false");

  if (r.has_moe) {
    o << ",\n  \"moe\": {\n";
    o << "    \"vram_gib\": " << r.moe_vram_gib << ",\n";
    o << "    \"direct_cg4_ms\": " << r.moe_direct_cg4_ms << ",\n";
    o << "    \"direct_cg4_tflops\": " << r.moe_direct_cg4_tflops << ",\n";
    o << "    \"direct_cg4_gbs\": " << r.moe_direct_cg4_gbs << ",\n";
    o << "    \"direct_cg2_ms\": " << r.moe_direct_cg2_ms << ",\n";
    o << "    \"direct_cg1_ms\": " << r.moe_direct_cg1_ms << ",\n";
    o << "    \"pair_ms\": " << r.moe_pair_ms << ",\n";
    o << "    \"oea_base_ms\": " << r.moe_oea_base_ms << ",\n";
    o << "    \"oea_pruned_ms\": " << r.moe_oea_pruned_ms << ",\n";
    o << "    \"oea_active_frac\": " << r.moe_oea_active_frac << ",\n";
    o << "    \"oea_speedup\": " << (r.moe_oea_base_ms / std::max(1e-9, r.moe_oea_pruned_ms))
      << ",\n";
    o << "    \"subprof\": {\n";
    o << "      \"shared_ms\": " << r.moe_sub_shared_ms << ",\n";
    o << "      \"group_ms\": " << r.moe_sub_group_ms << ",\n";
    o << "      \"quant_x_ms\": " << r.moe_sub_quant_x_ms << ",\n";
    o << "      \"w13_swiglu_ms\": " << r.moe_sub_w13_ms << ",\n";
    o << "      \"w2_direct_ms\": " << r.moe_sub_w2_ms << "\n";
    o << "    },\n";
    o << "    \"sqnr_vs_pair_db\": " << r.moe_sqnr_vs_pair << ",\n";
    o << "    \"cos_vs_pair\": " << std::setprecision(6) << r.moe_cos_vs_pair << ",\n";
    o << "    \"sqnr_vs_exact_db\": " << std::setprecision(4) << r.moe_sqnr_vs_exact << ",\n";
    o << "    \"cos_vs_exact\": " << std::setprecision(6) << r.moe_cos_vs_exact << ",\n";
    o << "    \"ok\": " << (r.moe_ok ? "true" : "false") << ",\n";
    o << "    \"sweep\": [\n";
    o << std::setprecision(4);
    for (size_t i = 0; i < r.moe_sweep.size(); ++i) {
      const auto& sw = r.moe_sweep[i];
      o << "      {\"mgroup\": " << sw.mgroup << ", \"cg\": " << sw.cg
        << ", \"fused_sh\": " << sw.fused_sh << ", \"ms\": " << sw.ms
        << ", \"tflops\": " << sw.tflops << ", \"shared_ms\": " << sw.shared_ms
        << ", \"group_ms\": " << sw.group_ms << ", \"quant_x_ms\": " << sw.quant_x_ms
        << ", \"w13_ms\": " << sw.w13_ms << ", \"w2_ms\": " << sw.w2_ms << "}"
        << (i + 1 < r.moe_sweep.size() ? "," : "") << "\n";
    }
    o << "    ]\n  }";
  }

  if (r.has_sa) {
    o << ",\n  \"sa\": {\n";
    o << "    \"vram_gib\": " << r.sa_vram_gib << ",\n";
    o << "    \"sqnr_db\": " << r.sa_sqnr << ",\n";
    o << "    \"cos\": " << std::setprecision(6) << r.sa_cos << std::setprecision(4) << ",\n";
    o << "    \"ok\": " << (r.sa_ok ? "true" : "false") << ",\n";
    o << "    \"win_16k_mq1_ms\": " << r.sa_win_16k_mq1_ms << ",\n";
    o << "    \"win_16k_mq4_ms\": " << r.sa_win_16k_mq4_ms << ",\n";
    o << "    \"cases\": [\n";
    for (size_t i = 0; i < r.sa_rows.size(); ++i) {
      const auto& sr = r.sa_rows[i];
      o << "      {\"rows\": " << sr.rows << ", \"n_idx\": " << sr.n_idx << ", \"ms\": " << sr.ms
        << ", \"gbs\": " << sr.gbs << ", \"proj_40l_ms\": " << sr.proj_40l_ms << "}"
        << (i + 1 < r.sa_rows.size() ? "," : "") << "\n";
    }
    o << "    ]\n  }";
  }

  if (r.has_dense) {
    o << ",\n  \"dense\": {\n";
    o << "    \"vram_gib\": " << r.dense_vram_gib << ",\n";
    o << "    \"attn_in_ms\": " << r.dense_attn_in_ms << ",\n";
    o << "    \"attn_out_ms\": " << r.dense_attn_out_ms << ",\n";
    o << "    \"total_ms\": " << r.dense_total_ms << ",\n";
    o << "    \"sqnr_db\": " << r.dense_sqnr << ",\n";
    o << "    \"cos\": " << std::setprecision(6) << r.dense_cos << std::setprecision(4) << ",\n";
    o << "    \"ok\": " << (r.dense_ok ? "true" : "false") << ",\n";
    o << "    \"matrices\": [\n";
    for (size_t i = 0; i < r.dense_rows.size(); ++i) {
      const auto& dr = r.dense_rows[i];
      o << "      {\"name\": \"" << json_escape(dr.name) << "\", \"m\": " << dr.m
        << ", \"n\": " << dr.n << ", \"k\": " << dr.k << ", \"count\": " << dr.count
        << ", \"ms\": " << dr.ms << ", \"tflops\": " << dr.tflops << "}"
        << (i + 1 < r.dense_rows.size() ? "," : "") << "\n";
    }
    o << "    ]\n  }";
  }

  if (r.has_decode) {
    o << ",\n  \"decode\": {\n";
    o << "    \"vram_gib\": " << r.decode_vram_gib << ",\n";
    o << "    \"sqnr_db\": " << r.decode_sqnr << ",\n";
    o << "    \"cos\": " << std::setprecision(6) << r.decode_cos << std::setprecision(4) << ",\n";
    o << "    \"ok\": " << (r.decode_ok ? "true" : "false") << ",\n";
    o << "    \"rows\": [\n";
    for (size_t i = 0; i < r.decode_rows.size(); ++i) {
      const auto& dr = r.decode_rows[i];
      o << "      {\"r\": " << dr.r << ", \"routed_ms\": " << dr.routed_ms
        << ", \"shared_ms\": " << dr.shared_ms << ", \"experts_ms\": " << dr.experts_ms
        << ", \"dense_ms\": " << dr.dense_ms << ", \"total_ms\": " << dr.total_ms
        << ", \"x40_ms\": " << dr.x40_ms << ", \"tok_s_per_layer\": " << dr.tok_s_per_layer << "}"
        << (i + 1 < r.decode_rows.size() ? "," : "") << "\n";
    }
    o << "    ],\n    \"sweep\": [\n";
    for (size_t i = 0; i < r.decode_sweep.size(); ++i) {
      const auto& sw = r.decode_sweep[i];
      o << "      {\"label\": \"" << json_escape(sw.label) << "\", \"r\": " << sw.r
        << ", \"ms\": " << sw.ms << "}" << (i + 1 < r.decode_sweep.size() ? "," : "") << "\n";
    }
    o << "    ]\n  }";
  }

  if (r.has_hc) {
    o << ",\n  \"hc\": {\n";
    o << "    \"vram_gib\": " << r.hc_vram_gib << ",\n";
    o << "    \"ms\": " << r.hc_ms << ",\n";
    o << "    \"gbs\": " << r.hc_gbs << ",\n";
    o << "    \"x80_ms\": " << r.hc_x80_ms << ",\n";
    o << "    \"sep_h32_ms\": " << r.hc_sep_h32_ms << ",\n";
    o << "    \"fused_h32_ms\": " << r.hc_fused_h32_ms << ",\n";
    o << "    \"sep_dual_ms\": " << r.hc_sep_dual_ms << ",\n";
    o << "    \"fused_dual_ms\": " << r.hc_fused_dual_ms << ",\n";
    o << "    \"ok\": " << (r.hc_ok ? "true" : "false") << "\n";
    o << "  }";
  }

  o << "\n}\n";
  std::ofstream f(path);
  if (!f) {
    std::fprintf(stderr, "ERROR: cannot write JSON to %s\n", path.c_str());
    std::exit(1);
  }
  f << o.str();
  std::printf("\nWrote sweep JSON -> %s\n", path.c_str());
}

void print_usage(const char* prog) {
  std::printf("Usage: %s [--suite all|moe|sa|dense|decode|hc] [--iters N] [--warmup N] [--json PATH]\n",
              prog);
}

}  // namespace

int main(int argc, char** argv) {
  std::string suite = "all";
  int iters = 10;
  int warmup = 5;
  std::string json_path;

  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--suite") == 0 && i + 1 < argc) {
      suite = argv[++i];
    } else if (std::strcmp(argv[i], "--iters") == 0 && i + 1 < argc) {
      iters = std::max(1, std::atoi(argv[++i]));
    } else if (std::strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) {
      warmup = std::max(0, std::atoi(argv[++i]));
    } else if (std::strcmp(argv[i], "--json") == 0 && i + 1 < argc) {
      json_path = argv[++i];
    } else if (std::strcmp(argv[i], "-h") == 0 || std::strcmp(argv[i], "--help") == 0) {
      print_usage(argv[0]);
      return 0;
    } else {
      std::fprintf(stderr, "Unknown argument: %s\n", argv[i]);
      print_usage(argv[0]);
      return 2;
    }
  }

  int dev = 0;
  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDevice(&dev));
  CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));

  SweepResults res{};
  res.gpu_name = prop.name;
  res.sm_major = prop.major;
  res.sm_minor = prop.minor;
  res.warmup = warmup;
  res.iters = iters;

  std::printf("blackfold_dsv41_sweep | GPU: %s (sm_%d%d) | suite=%s warmup=%d iters=%d\n",
              prop.name, prop.major, prop.minor, suite.c_str(), warmup, iters);

  const bool run_all = (suite == "all");
  if (run_all || suite == "moe") run_suite_moe(warmup, iters, res);
  if (run_all || suite == "sa") run_suite_sa(warmup, iters, res);
  if (run_all || suite == "dense") run_suite_dense(warmup, iters, res);
  if (run_all || suite == "decode") run_suite_decode(warmup, iters, res);
  if (run_all || suite == "hc") run_suite_hc(warmup, iters, res);
  if (!run_all && suite != "moe" && suite != "sa" && suite != "dense" && suite != "decode" &&
      suite != "hc") {
    std::fprintf(stderr, "Unknown suite: %s\n", suite.c_str());
    print_usage(argv[0]);
    return 2;
  }

  if (!json_path.empty()) write_json(json_path, res);
  std::printf("\nOVERALL SWEEP INTEGRITY: %s\n", res.all_ok ? "PASS" : "FAIL");
  return res.all_ok ? 0 : 1;
}
