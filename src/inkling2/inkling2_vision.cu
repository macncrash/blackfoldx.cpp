// Inkling-2 BF16 Vision Tower (patch embed + 32x32 bilinear pos + 23-layer ViT w/ axial 2D RoPE + 2x2 merger).
#include "blackfold/inkling2_vision.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#include "blackfold/qwen4_vision.hpp"
#include "blackfold/safetensors.hpp"

namespace bf::inkling2 {
namespace {

constexpr int kWidth = 1024;
constexpr int kHeads = 16;
constexpr int kHeadDim = 64;
constexpr int kPairs = kHeadDim / 2;  // 32
constexpr int kDepth = 23;
constexpr int kMlpInter = 4096;
constexpr int kPatch = 20;
constexpr int kMerge = 2;
constexpr int kSide = kPatch * kMerge;           // 40
constexpr int kPatchWidth = 3 * kPatch * kPatch; // 1200
constexpr int kGrid = 32;
constexpr int kMergedWidth = kMerge * kMerge * kWidth;  // 4096
constexpr float kRopeTheta = 10000.0f;

inline uint16_t f32_to_bf16_rne(float f) noexcept {
  uint32_t u = 0;
  std::memcpy(&u, &f, 4);
  if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
    return static_cast<uint16_t>((u >> 16) | 0x0040u);
  }
  const uint32_t lsb = (u >> 16) & 1u;
  u += 0x7FFFu + lsb;
  return static_cast<uint16_t>(u >> 16);
}

__device__ __forceinline__ float bf(const __nv_bfloat16 v) { return __bfloat162float(v); }
__device__ __forceinline__ __nv_bfloat16 tobf(float v) { return __float2bfloat16_rn(v); }
__device__ __forceinline__ float rbf(float v) { return bf(tobf(v)); }

__device__ __forceinline__ float gelu_erf(float x) {
  constexpr float kInvSqrt2 = 0.70710678118654752440f;
  return __fmul_rn(__fmul_rn(x, 0.5f), __fadd_rn(1.0f, erff(__fmul_rn(x, kInvSqrt2))));
}

// Block per sequence row r in [0..P]: row 0 = bf16(cls + cls_pos), row r = bf16(pe[r-1] + bf16(pos_bilinear)).
__global__ void __launch_bounds__(256)
ink2v_embed_kernel(const __nv_bfloat16* __restrict__ pe, const __nv_bfloat16* __restrict__ table,
                   const uint32_t* __restrict__ taps, const float* __restrict__ wts,
                   const __nv_bfloat16* __restrict__ cls, const __nv_bfloat16* __restrict__ cls_pos,
                   __nv_bfloat16* __restrict__ x) {
  const int r = blockIdx.x;
  for (int c = threadIdx.x; c < kWidth; c += 256) {
    float v = 0.0f;
    if (r == 0) {
      v = __fadd_rn(bf(cls[c]), bf(cls_pos[c]));
    } else {
      const int p = r - 1;
      float s = 0.0f;
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        s = __fadd_rn(s, __fmul_rn(bf(table[static_cast<int64_t>(taps[p * 4 + t]) * kWidth + c]),
                                   wts[p * 4 + t]));
      }
      v = __fadd_rn(bf(pe[static_cast<int64_t>(p) * kWidth + c]), rbf(s));
    }
    x[static_cast<int64_t>(r) * kWidth + c] = tobf(v);
  }
}

// LayerNorm over [R, D] with two-pass mean and variance.
__global__ void __launch_bounds__(256)
ink2v_layernorm_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
                       const __nv_bfloat16* __restrict__ b, __nv_bfloat16* __restrict__ y,
                       int D, float eps) {
  const int r = blockIdx.x;
  const __nv_bfloat16* xr = x + static_cast<int64_t>(r) * D;
  __nv_bfloat16* yr = y + static_cast<int64_t>(r) * D;
  __shared__ float sm[8];

  float sum = 0.0f;
  for (int c = threadIdx.x; c < D; c += 256) sum += bf(xr[c]);
  for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xFFFFFFFFu, sum, off);
  if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = sum;
  __syncthreads();
  if (threadIdx.x == 0) {
    float t = 0.0f;
    for (int i = 0; i < 8; ++i) t += sm[i];
    sm[0] = t / static_cast<float>(D);
  }
  __syncthreads();
  const float mean = sm[0];

  float sq = 0.0f;
  for (int c = threadIdx.x; c < D; c += 256) {
    const float d = bf(xr[c]) - mean;
    sq += d * d;
  }
  for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
  if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = sq;
  __syncthreads();
  if (threadIdx.x == 0) {
    float t = 0.0f;
    for (int i = 0; i < 8; ++i) t += sm[i];
    sm[0] = rsqrtf(t / static_cast<float>(D) + eps);
  }
  __syncthreads();
  const float rstd = sm[0];

  for (int c = threadIdx.x; c < D; c += 256) {
    const float v = (bf(xr[c]) - mean) * rstd * bf(w[c]) + bf(b[c]);
    yr[c] = tobf(v);
  }
}

// Axial 2D RoPE on q and k pairs (2j, 2j+1) in-place in qkv [R, 3 * kWidth].
__global__ void __launch_bounds__(256)
ink2v_rope_kernel(__nv_bfloat16* __restrict__ qkv, const float* __restrict__ cs,
                  const float* __restrict__ sn) {
  const int r = blockIdx.x;
  for (int i = threadIdx.x; i < 2 * kHeads * kPairs; i += 256) {
    const int j = i % kPairs;
    __nv_bfloat16* p = qkv + static_cast<int64_t>(r) * 3 * kWidth + (i / kPairs) * kHeadDim + 2 * j;
    const float c = cs[r * kPairs + j];
    const float s = sn[r * kPairs + j];
    const float a = bf(p[0]);
    const float b = bf(p[1]);
    p[0] = tobf(__fadd_rn(__fmul_rn(a, c), __fmul_rn(-b, s)));
    p[1] = tobf(__fadd_rn(__fmul_rn(b, c), __fmul_rn(a, s)));
  }
}

// Full bidirectional multi-head self-attention (16 heads x 64 dim, online softmax).
__global__ void __launch_bounds__(128)
ink2v_attn_kernel(const __nv_bfloat16* __restrict__ qkv, __nv_bfloat16* __restrict__ out, int R) {
  const int h = blockIdx.x;
  const int qi = blockIdx.y;
  if (h >= kHeads || qi >= R) return;

  __shared__ float s_q[kHeadDim];
  __shared__ float s_out[kHeadDim];
  __shared__ float s_score[128];
  __shared__ float s_max;
  __shared__ float s_sum;
  __shared__ float s_alpha;

  const size_t q_off = static_cast<size_t>(qi) * 3 * kWidth + h * kHeadDim;
  if (threadIdx.x < kHeadDim) {
    s_q[threadIdx.x] = bf(qkv[q_off + threadIdx.x]);
    s_out[threadIdx.x] = 0.0f;
  }
  if (threadIdx.x == 0) {
    s_max = -1e30f;
    s_sum = 0.0f;
  }
  __syncthreads();

  const float scale = rsqrtf(static_cast<float>(kHeadDim));
  constexpr int kTile = 128;

  for (int k0 = 0; k0 < R; k0 += kTile) {
    const int ki = k0 + threadIdx.x;
    float sc = -1e30f;
    if (ki < R) {
      const size_t k_off = static_cast<size_t>(ki) * 3 * kWidth + kWidth + h * kHeadDim;
      float dot = 0.0f;
#pragma unroll 4
      for (int d = 0; d < kHeadDim; ++d) {
        dot = fmaf(s_q[d], bf(qkv[k_off + d]), dot);
      }
      sc = dot * scale;
    }
    s_score[threadIdx.x] = sc;
    __syncthreads();

    if (threadIdx.x == 0) {
      float tmax = s_max;
      const int cnt = min(kTile, R - k0);
      for (int i = 0; i < cnt; ++i) {
        if (s_score[i] > tmax) tmax = s_score[i];
      }
      const float alpha = (s_sum > 0.0f) ? expf(s_max - tmax) : 0.0f;
      s_alpha = alpha;
      float lsum = s_sum * alpha;
      for (int i = 0; i < cnt; ++i) {
        const float w = expf(s_score[i] - tmax);
        s_score[i] = w;
        lsum += w;
      }
      s_max = tmax;
      s_sum = lsum;
    }
    __syncthreads();

    if (threadIdx.x < kHeadDim) {
      const int d = threadIdx.x;
      float acc = s_out[d] * s_alpha;
      const int cnt = min(kTile, R - k0);
      for (int i = 0; i < cnt; ++i) {
        const size_t v_off =
            static_cast<size_t>(k0 + i) * 3 * kWidth + 2u * kWidth + h * kHeadDim + d;
        acc = fmaf(s_score[i], bf(qkv[v_off]), acc);
      }
      s_out[d] = acc;
    }
    __syncthreads();
  }

  if (threadIdx.x < kHeadDim) {
    const float inv = (s_sum > 0.0f) ? (1.0f / s_sum) : 0.0f;
    out[static_cast<size_t>(qi) * kWidth + h * kHeadDim + threadIdx.x] =
        tobf(s_out[threadIdx.x] * inv);
  }
}

__global__ void __launch_bounds__(256)
ink2v_bias_kernel(const float* __restrict__ acc, const __nv_bfloat16* __restrict__ bias,
                  __nv_bfloat16* __restrict__ out, int N, int apply_gelu_erf) {
  const int c = blockIdx.y * 256 + threadIdx.x;
  if (c >= N) return;
  const int64_t at = static_cast<int64_t>(blockIdx.x) * N + c;
  float v = rbf(__fadd_rn(acc[at], bf(bias[c])));
  if (apply_gelu_erf) v = rbf(gelu_erf(v));
  out[at] = tobf(v);
}

__global__ void __launch_bounds__(256)
ink2v_gamma_resid_kernel(const __nv_bfloat16* __restrict__ y, const __nv_bfloat16* __restrict__ g,
                         __nv_bfloat16* __restrict__ x, int64_t count, int width) {
  const int64_t at = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  if (at >= count) return;
  const float scaled = rbf(__fmul_rn(bf(g[at % width]), bf(y[at])));
  x[at] = tobf(__fadd_rn(bf(x[at]), scaled));
}

__global__ void __launch_bounds__(256)
ink2v_gelu_erf_inplace_kernel(__nv_bfloat16* __restrict__ x, int64_t count) {
  const int64_t at = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  if (at >= count) return;
  x[at] = tobf(gelu_erf(bf(x[at])));
}

struct DevBuf {
  void* ptr = nullptr;
  size_t bytes = 0;
  ~DevBuf() { free(); }
  DevBuf() = default;
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;
  bool alloc(size_t n, std::string& err) {
    free();
    n = std::max<size_t>(n, 256u);
    const cudaError_t e = cudaMalloc(&ptr, n);
    if (e != cudaSuccess) {
      ptr = nullptr;
      bytes = 0;
      err = std::string("Inkling2Vision cudaMalloc(") + std::to_string(n) +
            ") failed: " + cudaGetErrorString(e);
      return false;
    }
    bytes = n;
    return true;
  }
  void free() {
    if (ptr) {
      cudaFree(ptr);
      ptr = nullptr;
      bytes = 0;
    }
  }
  uint64_t addr() const { return reinterpret_cast<uint64_t>(ptr); }
};

struct LayerW {
  uint64_t ln1_w = 0, ln1_b = 0;
  uint64_t qkv_w = 0, qkv_b = 0;
  uint64_t out_w = 0, out_b = 0;
  uint64_t ls1 = 0;
  uint64_t ln2_w = 0, ln2_b = 0;
  uint64_t fc1_w = 0, fc1_b = 0;
  uint64_t fc2_w = 0, fc2_b = 0;
  uint64_t ls2 = 0;
};

// Bilinear downscale RGB image when it exceeds max_tokens 40x40 cells.
void resize_rgb_bilinear(const bf::DecodedImageRgb& src, int dst_w, int dst_h,
                         bf::DecodedImageRgb& dst) {
  dst.width = dst_w;
  dst.height = dst_h;
  dst.rgb.resize(static_cast<size_t>(dst_w) * dst_h * 3u);
  const float sy = static_cast<float>(src.height) / static_cast<float>(dst_h);
  const float sx = static_cast<float>(src.width) / static_cast<float>(dst_w);
  for (int y = 0; y < dst_h; ++y) {
    float fy = std::clamp((y + 0.5f) * sy - 0.5f, 0.0f, static_cast<float>(src.height - 1));
    int y0 = static_cast<int>(std::floor(fy));
    int y1 = std::min(y0 + 1, src.height - 1);
    float wy = fy - static_cast<float>(y0);
    for (int x = 0; x < dst_w; ++x) {
      float fx = std::clamp((x + 0.5f) * sx - 0.5f, 0.0f, static_cast<float>(src.width - 1));
      int x0 = static_cast<int>(std::floor(fx));
      int x1 = std::min(x0 + 1, src.width - 1);
      float wx = fx - static_cast<float>(x0);
      const size_t i00 = (static_cast<size_t>(y0) * src.width + x0) * 3u;
      const size_t i01 = (static_cast<size_t>(y0) * src.width + x1) * 3u;
      const size_t i10 = (static_cast<size_t>(y1) * src.width + x0) * 3u;
      const size_t i11 = (static_cast<size_t>(y1) * src.width + x1) * 3u;
      const size_t o = (static_cast<size_t>(y) * dst_w + x) * 3u;
      for (int c = 0; c < 3; ++c) {
        const float v0 = src.rgb[i00 + c] + wx * (src.rgb[i01 + c] - src.rgb[i00 + c]);
        const float v1 = src.rgb[i10 + c] + wx * (src.rgb[i11 + c] - src.rgb[i10 + c]);
        const int v = static_cast<int>(std::lround(v0 + wy * (v1 - v0)));
        dst.rgb[o + c] = static_cast<uint8_t>(std::clamp(v, 0, 255));
      }
    }
  }
}

struct AxisTaps {
  uint32_t t[2];
  float w[2];
};

AxisTaps axis_taps(size_t index, size_t size) {
  const float src =
      (static_cast<float>(index) + 0.5f) * static_cast<float>(kGrid) / static_cast<float>(size) -
      0.5f;
  const float fl = std::floor(src);
  AxisTaps out{};
  for (int o = 0; o < 2; ++o) {
    const int raw = static_cast<int>(fl) + o;
    out.t[o] = static_cast<uint32_t>(std::clamp(raw, 0, kGrid - 1));
    out.w[o] = std::max(1.0f - std::fabs(src - fl - static_cast<float>(o)), 0.0f);
  }
  return out;
}

inline size_t align256(size_t n) { return (n + 255u) & ~size_t(255u); }

}  // namespace

struct Inkling2VisionEncoder::Impl {
  bool loaded = false;
  uint32_t max_tokens = kVisionDefaultMaxTokens;
  uint32_t proj_inter = kMlpInter;
  uint32_t text_hidden = 4608;
  float eps = 1e-5f;
  size_t total_bytes = 0;

  cudaStream_t stream = nullptr;
  cublasHandle_t cublas = nullptr;
  DevBuf cublas_ws;
  DevBuf weight_arena;

  uint64_t patch_w = 0;
  uint64_t table = 0;
  uint64_t cls = 0;
  uint64_t cls_pos = 0;
  uint64_t pre_w = 0;
  uint64_t pre_b = 0;
  uint64_t proj_in = 0;
  uint64_t proj_out = 0;
  LayerW layers[kDepth]{};

  // Scratch buffers for up to max_tokens.
  DevBuf px_buf;
  DevBuf x_buf;
  DevBuf xn_buf;
  DevBuf att_buf;
  DevBuf y_buf;
  DevBuf qkv_buf;
  DevBuf mid_buf;
  DevBuf acc_buf;
  DevBuf taps_buf;
  DevBuf wts_buf;
  DevBuf cs_buf;
  DevBuf sn_buf;
  DevBuf p1_buf;
  DevBuf out_buf;

  void gemm_bf16(uint64_t a, uint64_t w, uint64_t out, int M, int N, int K, bool out_bf16) const {
    const float alpha = 1.0f;
    const float beta = 0.0f;
    cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
                 reinterpret_cast<const void*>(w), CUDA_R_16BF, K,
                 reinterpret_cast<const void*>(a), CUDA_R_16BF, K, &beta,
                 reinterpret_cast<void*>(out), out_bf16 ? CUDA_R_16BF : CUDA_R_32F, N,
                 CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
  }
};

Inkling2VisionEncoder::Inkling2VisionEncoder() : impl_(std::make_unique<Impl>()) {}
Inkling2VisionEncoder::~Inkling2VisionEncoder() { unload(); }

void Inkling2VisionEncoder::unload() {
  if (!impl_) return;
  if (impl_->cublas) {
    cublasDestroy(impl_->cublas);
    impl_->cublas = nullptr;
  }
  if (impl_->stream) {
    cudaStreamSynchronize(impl_->stream);
    cudaStreamDestroy(impl_->stream);
    impl_->stream = nullptr;
  }
  impl_->cublas_ws.free();
  impl_->weight_arena.free();
  impl_->px_buf.free();
  impl_->x_buf.free();
  impl_->xn_buf.free();
  impl_->att_buf.free();
  impl_->y_buf.free();
  impl_->qkv_buf.free();
  impl_->mid_buf.free();
  impl_->acc_buf.free();
  impl_->taps_buf.free();
  impl_->wts_buf.free();
  impl_->cs_buf.free();
  impl_->sn_buf.free();
  impl_->p1_buf.free();
  impl_->out_buf.free();
  impl_->loaded = false;
  impl_->total_bytes = 0;
}

bool Inkling2VisionEncoder::is_loaded() const { return impl_ && impl_->loaded; }
size_t Inkling2VisionEncoder::device_bytes() const { return impl_ ? impl_->total_bytes : 0; }

bool Inkling2VisionEncoder::load(const bf::SafetensorsStore& store, const Inkling2Config& cfg,
                                 uint32_t max_tokens, std::string& err) {
  unload();
  const std::string pre = "model.visual.backbone.";
  if (!store.find(pre + "embeddings.patch_embedding.weight")) {
    // Checkpoint has no vision tower; stay gracefully unloaded.
    return true;
  }

  impl_->max_tokens = std::max<uint32_t>(1u, max_tokens);
  impl_->proj_inter = cfg.vision.enabled ? cfg.vision.projection_hidden_dim : kMlpInter;
  impl_->text_hidden = cfg.hidden_size;
  impl_->eps = cfg.vision.enabled ? cfg.vision.layer_norm_eps : 1e-5f;

  struct CopyJob {
    const uint8_t* src = nullptr;
    std::vector<uint8_t> owned;
    size_t off = 0;
    size_t len = 0;
  };
  std::vector<CopyJob> jobs;
  std::vector<uint64_t*> patches;
  size_t arena_used = 0;

  auto queue_raw = [&](const uint8_t* src, size_t nbytes, uint64_t& dst) {
    const size_t off = align256(arena_used);
    arena_used = off + nbytes;
    dst = off;
    patches.push_back(&dst);
    CopyJob j{};
    j.src = src;
    j.off = off;
    j.len = nbytes;
    jobs.push_back(std::move(j));
  };
  auto queue_owned = [&](std::vector<uint8_t>&& buf, uint64_t& dst) {
    const size_t nbytes = buf.size();
    const size_t off = align256(arena_used);
    arena_used = off + nbytes;
    dst = off;
    patches.push_back(&dst);
    CopyJob j{};
    j.owned = std::move(buf);
    j.src = j.owned.data();
    j.off = off;
    j.len = nbytes;
    jobs.push_back(std::move(j));
  };
  auto q_bf16 = [&](const std::string& name, size_t expected_elems, uint64_t& out) -> bool {
    const TensorView* tv = store.find(name);
    if (!tv || tv->dtype != DType::BF16 || tv->nbytes != expected_elems * 2u) {
      err = "vision missing/invalid BF16 tensor: " + name;
      return false;
    }
    queue_raw(tv->data, tv->nbytes, out);
    return true;
  };

  if (!q_bf16(pre + "embeddings.patch_embedding.weight", kWidth * kPatchWidth, impl_->patch_w)) return false;
  if (!q_bf16(pre + "embeddings.position_embedding", kGrid * kGrid * kWidth, impl_->table)) return false;
  if (!q_bf16(pre + "embeddings.class_embedding", kWidth, impl_->cls)) return false;
  if (!q_bf16(pre + "embeddings.cls_position_embedding", kWidth, impl_->cls_pos)) return false;
  if (!q_bf16(pre + "ln_pre.weight", kWidth, impl_->pre_w)) return false;
  if (!q_bf16(pre + "ln_pre.bias", kWidth, impl_->pre_b)) return false;
  if (!q_bf16("model.visual.proj_in.weight", static_cast<size_t>(impl_->proj_inter) * kMergedWidth, impl_->proj_in)) return false;
  if (!q_bf16("model.visual.proj_out.weight", static_cast<size_t>(impl_->text_hidden) * impl_->proj_inter, impl_->proj_out)) return false;

  for (int i = 0; i < kDepth; ++i) {
    const std::string lp = pre + "layers." + std::to_string(i) + ".";
    auto& lw = impl_->layers[i];
    if (!q_bf16(lp + "ln_1.weight", kWidth, lw.ln1_w)) return false;
    if (!q_bf16(lp + "ln_1.bias", kWidth, lw.ln1_b)) return false;
    if (!q_bf16(lp + "ln_2.weight", kWidth, lw.ln2_w)) return false;
    if (!q_bf16(lp + "ln_2.bias", kWidth, lw.ln2_b)) return false;
    if (!q_bf16(lp + "ls_1.gamma", kWidth, lw.ls1)) return false;
    if (!q_bf16(lp + "ls_2.gamma", kWidth, lw.ls2)) return false;

    std::vector<uint8_t> qkv_w(3u * kWidth * kWidth * 2u);
    std::vector<uint8_t> qkv_b(3u * kWidth * 2u);
    const char* which[3] = {"q", "k", "v"};
    for (int j = 0; j < 3; ++j) {
      const std::string wn = lp + "self_attn." + which[j] + "_proj.weight";
      const std::string bn = lp + "self_attn." + which[j] + "_proj.bias";
      const TensorView* wt = store.find(wn);
      const TensorView* bt = store.find(bn);
      if (!wt || wt->dtype != DType::BF16 || wt->nbytes != static_cast<size_t>(kWidth) * kWidth * 2u ||
          !bt || bt->dtype != DType::BF16 || bt->nbytes != static_cast<size_t>(kWidth) * 2u) {
        err = "vision missing/invalid qkv tensor at layer " + std::to_string(i);
        return false;
      }
      std::memcpy(qkv_w.data() + static_cast<size_t>(j) * kWidth * kWidth * 2u, wt->data, wt->nbytes);
      std::memcpy(qkv_b.data() + static_cast<size_t>(j) * kWidth * 2u, bt->data, bt->nbytes);
    }
    queue_owned(std::move(qkv_w), lw.qkv_w);
    queue_owned(std::move(qkv_b), lw.qkv_b);

    if (!q_bf16(lp + "self_attn.out_proj.weight", kWidth * kWidth, lw.out_w)) return false;
    if (!q_bf16(lp + "self_attn.out_proj.bias", kWidth, lw.out_b)) return false;
    if (!q_bf16(lp + "mlp.c_fc.weight", static_cast<size_t>(kMlpInter) * kWidth, lw.fc1_w)) return false;
    if (!q_bf16(lp + "mlp.c_fc.bias", kMlpInter, lw.fc1_b)) return false;
    if (!q_bf16(lp + "mlp.c_proj.weight", static_cast<size_t>(kWidth) * kMlpInter, lw.fc2_w)) return false;
    if (!q_bf16(lp + "mlp.c_proj.bias", kWidth, lw.fc2_b)) return false;
  }

  if (cudaStreamCreate(&impl_->stream) != cudaSuccess) {
    err = "Inkling2Vision cudaStreamCreate failed";
    unload();
    return false;
  }
  if (cublasCreate(&impl_->cublas) != CUBLAS_STATUS_SUCCESS) {
    err = "Inkling2Vision cublasCreate failed";
    unload();
    return false;
  }
  cublasSetStream(impl_->cublas, impl_->stream);
  if (!impl_->cublas_ws.alloc(16ull << 20, err)) {
    unload();
    return false;
  }
  cublasSetWorkspace(impl_->cublas, impl_->cublas_ws.ptr, impl_->cublas_ws.bytes);

  if (!impl_->weight_arena.alloc(arena_used, err)) {
    unload();
    return false;
  }
  const uint64_t base = impl_->weight_arena.addr();
  for (uint64_t* p : patches) *p += base;
  auto* dst_base = static_cast<uint8_t*>(impl_->weight_arena.ptr);
  for (const auto& j : jobs) {
    const cudaError_t ce =
        cudaMemcpyAsync(dst_base + j.off, j.src, j.len, cudaMemcpyHostToDevice, impl_->stream);
    if (ce != cudaSuccess) {
      err = std::string("Inkling2Vision H2D failed: ") + cudaGetErrorString(ce);
      unload();
      return false;
    }
  }

  const size_t P = static_cast<size_t>(impl_->max_tokens) * kMerge * kMerge;
  const size_t R = P + 1u;
  if (!impl_->px_buf.alloc(P * kPatchWidth * 2u, err) ||
      !impl_->x_buf.alloc(R * kWidth * 2u, err) ||
      !impl_->xn_buf.alloc(R * kWidth * 2u, err) ||
      !impl_->att_buf.alloc(R * kWidth * 2u, err) ||
      !impl_->y_buf.alloc(R * kWidth * 2u, err) ||
      !impl_->qkv_buf.alloc(R * 3u * kWidth * 2u, err) ||
      !impl_->mid_buf.alloc(R * kMlpInter * 2u, err) ||
      !impl_->acc_buf.alloc(R * kMlpInter * 4u, err) ||
      !impl_->taps_buf.alloc(P * 4u * 4u, err) ||
      !impl_->wts_buf.alloc(P * 4u * 4u, err) ||
      !impl_->cs_buf.alloc(R * kPairs * 4u, err) ||
      !impl_->sn_buf.alloc(R * kPairs * 4u, err) ||
      !impl_->p1_buf.alloc(static_cast<size_t>(impl_->max_tokens) * impl_->proj_inter * 2u, err) ||
      !impl_->out_buf.alloc(static_cast<size_t>(impl_->max_tokens) * impl_->text_hidden * 2u, err)) {
    unload();
    return false;
  }

  cudaStreamSynchronize(impl_->stream);
  impl_->total_bytes = impl_->weight_arena.bytes + impl_->cublas_ws.bytes + impl_->px_buf.bytes +
                       impl_->x_buf.bytes + impl_->xn_buf.bytes + impl_->att_buf.bytes +
                       impl_->y_buf.bytes + impl_->qkv_buf.bytes + impl_->mid_buf.bytes +
                       impl_->acc_buf.bytes + impl_->taps_buf.bytes + impl_->wts_buf.bytes +
                       impl_->cs_buf.bytes + impl_->sn_buf.bytes + impl_->p1_buf.bytes +
                       impl_->out_buf.bytes;
  impl_->loaded = true;
  std::cerr << "blackfold-inkling2: loaded BF16 vision tower ("
            << (impl_->weight_arena.bytes / (1024.0 * 1024.0)) << " MiB weights, "
            << (impl_->total_bytes / (1024.0 * 1024.0)) << " MiB total, max_tokens="
            << impl_->max_tokens << ")\n";
  return true;
}

bool Inkling2VisionEncoder::encode_image_bytes(const uint8_t* data, size_t len,
                                               EncodedInkling2Image& out, std::string& err) {
  if (!is_loaded()) {
    err = "Inkling2 vision tower is not loaded";
    return false;
  }
  bf::DecodedImageRgb raw_img;
  if (!bf::decode_image_to_rgb(data, len, raw_img, err)) return false;

  // Keep images <= max_tokens completely unresized (exact Inkling2ImageProcessor behavior);
  // gracefully downscale oversized images (> 1280x1280) to fit max_tokens.
  bf::DecodedImageRgb scaled_img;
  const bf::DecodedImageRgb* img = &raw_img;
  uint32_t rows = static_cast<uint32_t>((img->height + kSide - 1) / kSide);
  uint32_t cols = static_cast<uint32_t>((img->width + kSide - 1) / kSide);
  if (static_cast<uint64_t>(rows) * cols > impl_->max_tokens) {
    const double scale = std::sqrt(static_cast<double>(impl_->max_tokens) * kSide * kSide /
                                   (static_cast<double>(img->width) * img->height)) *
                         0.95;
    int nw = std::max(kSide, static_cast<int>(std::floor(img->width * scale)));
    int nh = std::max(kSide, static_cast<int>(std::floor(img->height * scale)));
    while (static_cast<uint64_t>((nh + kSide - 1) / kSide) * ((nw + kSide - 1) / kSide) >
           impl_->max_tokens) {
      nw = std::max(kSide, static_cast<int>(nw * 0.9));
      nh = std::max(kSide, static_cast<int>(nh * 0.9));
    }
    resize_rgb_bilinear(raw_img, nw, nh, scaled_img);
    img = &scaled_img;
    rows = static_cast<uint32_t>((img->height + kSide - 1) / kSide);
    cols = static_cast<uint32_t>((img->width + kSide - 1) / kSide);
  }

  const size_t T = static_cast<size_t>(rows) * cols;
  const size_t P = T * kMerge * kMerge;
  const size_t R = P + 1u;

  // Build normalized patch rows [P, 1200] BF16 directly in merge order.
  std::vector<uint16_t> h_px(P * kPatchWidth);
  constexpr float kMean = 127.5f;
  constexpr float kInvStd = 1.0f / 127.5f;
  constexpr float kPadVal = (-1.0f - kMean) * kInvStd;
  for (size_t i = 0; i < P; ++i) {
    const size_t t = i / 4u;
    const size_t my = (i % 4u) / 2u;
    const size_t mx = i % 2u;
    const size_t tr = t / cols;
    const size_t tc = t % cols;
    const size_t y0 = tr * kSide + my * kPatch;
    const size_t x0 = tc * kSide + mx * kPatch;
    uint16_t* dst = h_px.data() + i * kPatchWidth;
    for (int py = 0; py < kPatch; ++py) {
      const size_t iy = y0 + py;
      for (int px = 0; px < kPatch; ++px) {
        const size_t ix = x0 + px;
        const size_t o = (static_cast<size_t>(py) * kPatch + px) * 3u;
        if (iy < static_cast<size_t>(img->height) && ix < static_cast<size_t>(img->width)) {
          const size_t src_off = (iy * img->width + ix) * 3u;
          for (int ch = 0; ch < 3; ++ch) {
            dst[o + ch] = f32_to_bf16_rne((static_cast<float>(img->rgb[src_off + ch]) - kMean) * kInvStd);
          }
        } else {
          const uint16_t pv = f32_to_bf16_rne(kPadVal);
          dst[o + 0] = pv;
          dst[o + 1] = pv;
          dst[o + 2] = pv;
        }
      }
    }
  }

  // Build bilinear position taps [P, 4] and rotary cos/sin [R, 32].
  std::vector<uint32_t> h_taps(P * 4u);
  std::vector<float> h_wts(P * 4u);
  const size_t H_grid = static_cast<size_t>(rows) * kMerge;
  const size_t W_grid = static_cast<size_t>(cols) * kMerge;
  for (size_t i = 0; i < P; ++i) {
    const size_t t = i / 4u;
    const size_t gr = (t / cols) * kMerge + ((i % 4u) / 2u);
    const size_t gc = (t % cols) * kMerge + (i % 2u);
    const AxisTaps ht = axis_taps(gr, H_grid);
    const AxisTaps wt = axis_taps(gc, W_grid);
    for (int a = 0; a < 2; ++a) {
      for (int b = 0; b < 2; ++b) {
        h_taps[i * 4u + a * 2 + b] = ht.t[a] * kGrid + wt.t[b];
        h_wts[i * 4u + a * 2 + b] = ht.w[a] * wt.w[b];
      }
    }
  }

  std::vector<float> h_cs(R * kPairs);
  std::vector<float> h_sn(R * kPairs);
  float inv[kPairs / 2];
  for (int i = 0; i < kPairs / 2; ++i) {
    inv[i] = 1.0f / std::pow(kRopeTheta, static_cast<float>(2 * i) / static_cast<float>(kPairs));
  }
  for (size_t r = 0; r < R; ++r) {
    size_t rr = 0, cc = 0;
    if (r > 0) {
      const size_t p = r - 1u;
      const size_t t = p / 4u;
      rr = (t / cols) * kMerge + ((p % 4u) / 2u) + 1u;
      cc = (t % cols) * kMerge + (p % 2u) + 1u;
    }
    for (int j = 0; j < kPairs; ++j) {
      const float pos = static_cast<float>((j < kPairs / 2) ? cc : rr);
      const float ang = pos * inv[j % (kPairs / 2)];
      h_cs[r * kPairs + j] = std::cos(ang);
      h_sn[r * kPairs + j] = std::sin(ang);
    }
  }

  cudaStream_t s = impl_->stream;
  cudaMemcpyAsync(impl_->px_buf.ptr, h_px.data(), h_px.size() * 2u, cudaMemcpyHostToDevice, s);
  cudaMemcpyAsync(impl_->taps_buf.ptr, h_taps.data(), h_taps.size() * 4u, cudaMemcpyHostToDevice, s);
  cudaMemcpyAsync(impl_->wts_buf.ptr, h_wts.data(), h_wts.size() * 4u, cudaMemcpyHostToDevice, s);
  cudaMemcpyAsync(impl_->cs_buf.ptr, h_cs.data(), h_cs.size() * 4u, cudaMemcpyHostToDevice, s);
  cudaMemcpyAsync(impl_->sn_buf.ptr, h_sn.data(), h_sn.size() * 4u, cudaMemcpyHostToDevice, s);

  // Patch embed Linear: [P, 1200] x [1024, 1200]^T -> y_buf [P, 1024] BF16
  impl_->gemm_bf16(impl_->px_buf.addr(), impl_->patch_w, impl_->y_buf.addr(),
                   static_cast<int>(P), kWidth, kPatchWidth, true);

  // Prepend CLS + add bilinearly interpolated 32x32 position embeddings -> xn_buf [R, 1024]
  ink2v_embed_kernel<<<dim3(static_cast<uint32_t>(R)), dim3(256), 0, s>>>(
      reinterpret_cast<const __nv_bfloat16*>(impl_->y_buf.ptr),
      reinterpret_cast<const __nv_bfloat16*>(impl_->table),
      reinterpret_cast<const uint32_t*>(impl_->taps_buf.ptr),
      reinterpret_cast<const float*>(impl_->wts_buf.ptr),
      reinterpret_cast<const __nv_bfloat16*>(impl_->cls),
      reinterpret_cast<const __nv_bfloat16*>(impl_->cls_pos),
      reinterpret_cast<__nv_bfloat16*>(impl_->xn_buf.ptr));

  // ln_pre -> x_buf [R, 1024]
  ink2v_layernorm_kernel<<<dim3(static_cast<uint32_t>(R)), dim3(256), 0, s>>>(
      reinterpret_cast<const __nv_bfloat16*>(impl_->xn_buf.ptr),
      reinterpret_cast<const __nv_bfloat16*>(impl_->pre_w),
      reinterpret_cast<const __nv_bfloat16*>(impl_->pre_b),
      reinterpret_cast<__nv_bfloat16*>(impl_->x_buf.ptr), kWidth, impl_->eps);

  // 23 ViT layers
  const int64_t r_width = static_cast<int64_t>(R) * kWidth;
  for (int li = 0; li < kDepth; ++li) {
    const auto& l = impl_->layers[li];
    ink2v_layernorm_kernel<<<dim3(static_cast<uint32_t>(R)), dim3(256), 0, s>>>(
        reinterpret_cast<const __nv_bfloat16*>(impl_->x_buf.ptr),
        reinterpret_cast<const __nv_bfloat16*>(l.ln1_w),
        reinterpret_cast<const __nv_bfloat16*>(l.ln1_b),
        reinterpret_cast<__nv_bfloat16*>(impl_->xn_buf.ptr), kWidth, impl_->eps);

    impl_->gemm_bf16(impl_->xn_buf.addr(), l.qkv_w, impl_->acc_buf.addr(),
                     static_cast<int>(R), 3 * kWidth, kWidth, false);
    ink2v_bias_kernel<<<dim3(static_cast<uint32_t>(R), (3 * kWidth + 255) / 256), dim3(256), 0, s>>>(
        reinterpret_cast<const float*>(impl_->acc_buf.ptr),
        reinterpret_cast<const __nv_bfloat16*>(l.qkv_b),
        reinterpret_cast<__nv_bfloat16*>(impl_->qkv_buf.ptr), 3 * kWidth, 0);

    ink2v_rope_kernel<<<dim3(static_cast<uint32_t>(R)), dim3(256), 0, s>>>(
        reinterpret_cast<__nv_bfloat16*>(impl_->qkv_buf.ptr),
        reinterpret_cast<const float*>(impl_->cs_buf.ptr),
        reinterpret_cast<const float*>(impl_->sn_buf.ptr));

    ink2v_attn_kernel<<<dim3(kHeads, static_cast<uint32_t>(R)), dim3(128), 0, s>>>(
        reinterpret_cast<const __nv_bfloat16*>(impl_->qkv_buf.ptr),
        reinterpret_cast<__nv_bfloat16*>(impl_->att_buf.ptr), static_cast<int>(R));

    impl_->gemm_bf16(impl_->att_buf.addr(), l.out_w, impl_->acc_buf.addr(),
                     static_cast<int>(R), kWidth, kWidth, false);
    ink2v_bias_kernel<<<dim3(static_cast<uint32_t>(R), (kWidth + 255) / 256), dim3(256), 0, s>>>(
        reinterpret_cast<const float*>(impl_->acc_buf.ptr),
        reinterpret_cast<const __nv_bfloat16*>(l.out_b),
        reinterpret_cast<__nv_bfloat16*>(impl_->y_buf.ptr), kWidth, 0);
    ink2v_gamma_resid_kernel<<<dim3(static_cast<uint32_t>((r_width + 255) / 256)), dim3(256), 0, s>>>(
        reinterpret_cast<const __nv_bfloat16*>(impl_->y_buf.ptr),
        reinterpret_cast<const __nv_bfloat16*>(l.ls1),
        reinterpret_cast<__nv_bfloat16*>(impl_->x_buf.ptr), r_width, kWidth);

    ink2v_layernorm_kernel<<<dim3(static_cast<uint32_t>(R)), dim3(256), 0, s>>>(
        reinterpret_cast<const __nv_bfloat16*>(impl_->x_buf.ptr),
        reinterpret_cast<const __nv_bfloat16*>(l.ln2_w),
        reinterpret_cast<const __nv_bfloat16*>(l.ln2_b),
        reinterpret_cast<__nv_bfloat16*>(impl_->xn_buf.ptr), kWidth, impl_->eps);

    impl_->gemm_bf16(impl_->xn_buf.addr(), l.fc1_w, impl_->acc_buf.addr(),
                     static_cast<int>(R), kMlpInter, kWidth, false);
    ink2v_bias_kernel<<<dim3(static_cast<uint32_t>(R), (kMlpInter + 255) / 256), dim3(256), 0, s>>>(
        reinterpret_cast<const float*>(impl_->acc_buf.ptr),
        reinterpret_cast<const __nv_bfloat16*>(l.fc1_b),
        reinterpret_cast<__nv_bfloat16*>(impl_->mid_buf.ptr), kMlpInter, 1);

    impl_->gemm_bf16(impl_->mid_buf.addr(), l.fc2_w, impl_->acc_buf.addr(),
                     static_cast<int>(R), kWidth, kMlpInter, false);
    ink2v_bias_kernel<<<dim3(static_cast<uint32_t>(R), (kWidth + 255) / 256), dim3(256), 0, s>>>(
        reinterpret_cast<const float*>(impl_->acc_buf.ptr),
        reinterpret_cast<const __nv_bfloat16*>(l.fc2_b),
        reinterpret_cast<__nv_bfloat16*>(impl_->y_buf.ptr), kWidth, 0);
    ink2v_gamma_resid_kernel<<<dim3(static_cast<uint32_t>((r_width + 255) / 256)), dim3(256), 0, s>>>(
        reinterpret_cast<const __nv_bfloat16*>(impl_->y_buf.ptr),
        reinterpret_cast<const __nv_bfloat16*>(l.ls2),
        reinterpret_cast<__nv_bfloat16*>(impl_->x_buf.ptr), r_width, kWidth);
  }

  // 2x2 merger projector (skip CLS row 0 -> 4 consecutive 1024-wide patches = 4096-wide token row)
  impl_->gemm_bf16(impl_->x_buf.addr() + kWidth * 2u, impl_->proj_in, impl_->p1_buf.addr(),
                   static_cast<int>(T), static_cast<int>(impl_->proj_inter), kMergedWidth, true);
  const int64_t t_inter = static_cast<int64_t>(T) * impl_->proj_inter;
  ink2v_gelu_erf_inplace_kernel<<<dim3(static_cast<uint32_t>((t_inter + 255) / 256)), dim3(256), 0, s>>>(
      reinterpret_cast<__nv_bfloat16*>(impl_->p1_buf.ptr), t_inter);
  impl_->gemm_bf16(impl_->p1_buf.addr(), impl_->proj_out, impl_->out_buf.addr(),
                   static_cast<int>(T), static_cast<int>(impl_->text_hidden),
                   static_cast<int>(impl_->proj_inter), true);

  out.rows = rows;
  out.cols = cols;
  out.hidden_size = impl_->text_hidden;
  out.embeds_bf16.resize(T * impl_->text_hidden);
  cudaMemcpyAsync(out.embeds_bf16.data(), impl_->out_buf.ptr, out.embeds_bf16.size() * 2u,
                  cudaMemcpyDeviceToHost, s);
  const cudaError_t ce = cudaStreamSynchronize(s);
  if (ce != cudaSuccess) {
    err = std::string("Inkling2Vision forward CUDA error: ") + cudaGetErrorString(ce);
    return false;
  }
  return true;
}

}  // namespace bf::inkling2
