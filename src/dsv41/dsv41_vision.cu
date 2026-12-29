// DeepSeek-V4.1-Flash BF16 Vision Tower (PatchEmbed 14x14 + 32-layer ViT w/ 2D split-half RoPE
// + RMSNorm + SwiGLU + 3x3 Aligner + image_start/image_newline/image_end delimiters).
#include "blackfold/dsv41_vision.hpp"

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

namespace bf::dsv41 {
namespace {

constexpr int kVisionLayers = 32;
constexpr int kVisionDim = 1024;
constexpr int kVisionHeads = 16;
constexpr int kHeadDim = 64;          // kVisionDim / kVisionHeads
constexpr int kRopeDim = 32;          // kHeadDim / 2 (16 h-freqs + 16 w-freqs)
constexpr int kInterDim = 2816;       // SwiGLU hidden (w1 is 2*2816 = 5632)
constexpr int kPatch = 14;
constexpr int kPatchDim = 3 * kPatch * kPatch;  // 588
constexpr int kDownsample = 3;
constexpr int kAlignerIn = kVisionDim * kDownsample * kDownsample;  // 9216
constexpr int kMinPixels = 544 * 544;  // 295936
constexpr float kRopeTheta = 10000.0f;
constexpr float kRmsEps = 1e-6f;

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

__device__ __forceinline__ float gelu_erf(float x) {
  constexpr float kInvSqrt2 = 0.70710678118654752440f;
  return __fmul_rn(__fmul_rn(x, 0.5f), __fadd_rn(1.0f, erff(__fmul_rn(x, kInvSqrt2))));
}

// RMSNorm over [R, D], BF16 input/weight/output, FP32 accumulation.
__global__ void __launch_bounds__(256)
dsv41v_rmsnorm_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
                      __nv_bfloat16* __restrict__ y, int D, float eps) {
  const int r = blockIdx.x;
  const __nv_bfloat16* xr = x + static_cast<int64_t>(r) * D;
  __nv_bfloat16* yr = y + static_cast<int64_t>(r) * D;
  __shared__ float sm[8];

  float sq = 0.0f;
  for (int c = threadIdx.x; c < D; c += 256) {
    const float v = bf(xr[c]);
    sq += v * v;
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
    yr[c] = tobf(bf(xr[c]) * rstd * bf(w[c]));
  }
}

// Add BF16 bias in-place on [R, N], with optional GELU or residual add into resid.
__global__ void __launch_bounds__(256)
dsv41v_bias_kernel(__nv_bfloat16* __restrict__ y, const __nv_bfloat16* __restrict__ bias,
                   int N, int apply_gelu) {
  const int c = blockIdx.y * 256 + threadIdx.x;
  if (c >= N) return;
  const int64_t at = static_cast<int64_t>(blockIdx.x) * N + c;
  float v = bf(y[at]) + bf(bias[c]);
  if (apply_gelu) v = gelu_erf(v);
  y[at] = tobf(v);
}

// x[r, c] += y[r, c] + (bias ? bias[c] : 0)
__global__ void __launch_bounds__(256)
dsv41v_resid_add_kernel(__nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ y,
                        const __nv_bfloat16* __restrict__ bias, int N) {
  const int c = blockIdx.y * 256 + threadIdx.x;
  if (c >= N) return;
  const int64_t at = static_cast<int64_t>(blockIdx.x) * N + c;
  float v = bf(x[at]) + bf(y[at]);
  if (bias) v += bf(bias[c]);
  x[at] = tobf(v);
}

// Split-half 2D RoPE on q and k inside qkv [R, 3 * kVisionDim].
// Matches vision.py: x1, x2 = x.chunk(2, dim=-1); [x1*cos - x2*sin, x2*cos + x1*sin].
__global__ void __launch_bounds__(256)
dsv41v_rope_kernel(__nv_bfloat16* __restrict__ qkv, const float* __restrict__ cs,
                   const float* __restrict__ sn) {
  const int r = blockIdx.x;
  // 2 (q and k) * 16 heads * 32 pairs = 1024 elements per row.
  for (int i = threadIdx.x; i < 2 * kVisionHeads * kRopeDim; i += 256) {
    const int j = i % kRopeDim;
    const int head_slot = i / kRopeDim;  // 0..15 for q, 16..31 for k
    __nv_bfloat16* p =
        qkv + static_cast<int64_t>(r) * 3 * kVisionDim + head_slot * kHeadDim;
    const float c = cs[static_cast<int64_t>(r) * kRopeDim + j];
    const float s = sn[static_cast<int64_t>(r) * kRopeDim + j];
    const float x1 = bf(p[j]);
    const float x2 = bf(p[j + kRopeDim]);
    p[j] = tobf(x1 * c - x2 * s);
    p[j + kRopeDim] = tobf(x2 * c + x1 * s);
  }
}

// Full bidirectional multi-head self-attention (16 heads x 64 dim, online softmax).
__global__ void __launch_bounds__(128)
dsv41v_attn_kernel(const __nv_bfloat16* __restrict__ qkv, __nv_bfloat16* __restrict__ out, int R) {
  const int h = blockIdx.x;
  const int qi = blockIdx.y;
  if (h >= kVisionHeads || qi >= R) return;

  __shared__ float s_q[kHeadDim];
  __shared__ float s_out[kHeadDim];
  __shared__ float s_score[128];
  __shared__ float s_max;
  __shared__ float s_sum;
  __shared__ float s_alpha;

  const size_t q_off = static_cast<size_t>(qi) * 3 * kVisionDim + h * kHeadDim;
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
      const size_t k_off = static_cast<size_t>(ki) * 3 * kVisionDim + kVisionDim + h * kHeadDim;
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
            static_cast<size_t>(k0 + i) * 3 * kVisionDim + 2u * kVisionDim + h * kHeadDim + d;
        acc = fmaf(s_score[i], bf(qkv[v_off]), acc);
      }
      s_out[d] = acc;
    }
    __syncthreads();
  }

  if (threadIdx.x < kHeadDim) {
    const float inv = (s_sum > 0.0f) ? (1.0f / s_sum) : 0.0f;
    out[static_cast<size_t>(qi) * kVisionDim + h * kHeadDim + threadIdx.x] =
        tobf(s_out[threadIdx.x] * inv);
  }
}

// SwiGLU: mid [R, 2 * kInterDim] -> act [R, kInterDim], gate = mid[:, 0..I-1], up = mid[:, I..2I-1].
__global__ void __launch_bounds__(256)
dsv41v_swiglu_kernel(const __nv_bfloat16* __restrict__ mid, __nv_bfloat16* __restrict__ act,
                     int inter) {
  const int c = blockIdx.y * 256 + threadIdx.x;
  if (c >= inter) return;
  const int64_t r = blockIdx.x;
  const float g = bf(mid[r * (2 * inter) + c]);
  const float u = bf(mid[r * (2 * inter) + inter + c]);
  const float silu = g / (1.0f + expf(-g));
  act[r * inter + c] = tobf(silu * u);
}

// 3x3 zero-padded unfold matching PyTorch:
//   x.view(n_h, n_w, C).permute(2, 0, 1) -> F.pad(..., (0, -n_w%3, 0, -n_h%3))
//   -> F.unfold(3, stride=3).transpose(0, 1)  => [n_llm_h * n_llm_w, C * 9]
//   with channel c outermost, then kh (0..2), then kw (0..2): col = c * 9 + kh * 3 + kw.
__global__ void __launch_bounds__(256)
dsv41v_unfold3x3_kernel(const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out,
                        int n_h, int n_w, int n_llm_h, int n_llm_w) {
  const int l = blockIdx.x;
  if (l >= n_llm_h * n_llm_w) return;
  const int lh = l / n_llm_w;
  const int lw = l % n_llm_w;
  __nv_bfloat16* dst = out + static_cast<int64_t>(l) * kAlignerIn;

  for (int c = threadIdx.x; c < kVisionDim; c += 256) {
#pragma unroll
    for (int kh = 0; kh < kDownsample; ++kh) {
      const int vh = lh * kDownsample + kh;
#pragma unroll
      for (int kw = 0; kw < kDownsample; ++kw) {
        const int vw = lw * kDownsample + kw;
        __nv_bfloat16 val = __float2bfloat16_rn(0.0f);
        if (vh < n_h && vw < n_w) {
          val = x[(static_cast<int64_t>(vh) * n_w + vw) * kVisionDim + c];
        }
        dst[c * 9 + kh * 3 + kw] = val;
      }
    }
  }
}

struct DevBuf {
  void* ptr = nullptr;
  size_t bytes = 0;
  ~DevBuf() { free(); }
  DevBuf() = default;
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;
  bool alloc(size_t n, std::string& err) {
    if (ptr && bytes >= n) return true;
    free();
    n = std::max<size_t>(n, 256u);
    const cudaError_t e = cudaMalloc(&ptr, n);
    if (e != cudaSuccess) {
      ptr = nullptr;
      bytes = 0;
      err = std::string("Dsv41Vision cudaMalloc(") + std::to_string(n) +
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

struct BlockW {
  uint64_t norm1_w = 0;
  uint64_t wqkv_w = 0, wqkv_b = 0;
  uint64_t wo_w = 0, wo_b = 0;
  uint64_t norm2_w = 0;
  uint64_t mlp_w1 = 0;
  uint64_t mlp_w2 = 0;
};

inline size_t align256(size_t n) { return (n + 255u) & ~size_t(255u); }

inline int num_image_tokens(int n_llm_h, int n_llm_w) {
  return n_llm_h * (n_llm_w + 1) + 2;
}

void llm_grid(int best_h, int best_w, int& n_llm_h, int& n_llm_w) {
  n_llm_h = ((best_h / kPatch) + kDownsample - 1) / kDownsample;
  n_llm_w = ((best_w / kPatch) + kDownsample - 1) / kDownsample;
}

void solve_resize_ratio(int height, int width, int max_n_token, int& out_h, int& out_w) {
  const double r = static_cast<double>(height) / static_cast<double>(width);
  const double max_w_f = std::sqrt(static_cast<double>(max_n_token - 2) / r + 0.25) - 0.5;
  const double max_h_f = max_w_f * r;
  const int cell = kPatch * kDownsample;
  if (max_w_f < 1.0) {
    out_h = ((max_n_token - 2) / 2) * cell;
    out_w = cell;
    return;
  }
  if (max_h_f < 1.0) {
    out_h = cell;
    out_w = (max_n_token - 3) * cell;
    return;
  }
  const double beta =
      std::min(std::floor(max_w_f) * cell / static_cast<double>(width),
               std::floor(max_h_f) * cell / static_cast<double>(height));
  out_h = std::max(kPatch, static_cast<int>(std::floor(height * beta / kPatch)) * kPatch);
  out_w = std::max(kPatch, static_cast<int>(std::floor(width * beta / kPatch)) * kPatch);
}

void plan_image_grid(int orig_w, int orig_h, int& n_llm_h, int& n_llm_w, int& best_h,
                     int& best_w) {
  int w = std::max(1, orig_w);
  int h = std::max(1, orig_h);
  const int64_t area = static_cast<int64_t>(w) * h;
  if (area > 0 && area < kMinPixels) {
    const double ratio = std::sqrt(static_cast<double>(kMinPixels) / static_cast<double>(area));
    w = std::max(1, static_cast<int>(w * ratio));
    h = std::max(1, static_cast<int>(h * ratio));
  }
  best_w = ((w + kPatch - 1) / kPatch) * kPatch;
  best_h = ((h + kPatch - 1) / kPatch) * kPatch;
  llm_grid(best_h, best_w, n_llm_h, n_llm_w);
  if (num_image_tokens(n_llm_h, n_llm_w) > kVisionMaxTokens) {
    solve_resize_ratio(h, w, kVisionMaxTokens, best_h, best_w);
    llm_grid(best_h, best_w, n_llm_h, n_llm_w);
  }
}

// Equivalent to PIL.ImageOps.pad(image, (dst_w, dst_h), color=(127, 127, 127)):
// aspect-preserving bilinear resize to fit (dst_w, dst_h), centered on (127, 127, 127) canvas.
void resize_and_pad_rgb(const bf::DecodedImageRgb& src, int dst_w, int dst_h,
                        std::vector<uint8_t>& canvas) {
  canvas.assign(static_cast<size_t>(dst_w) * dst_h * 3u, 127u);
  if (src.width <= 0 || src.height <= 0) return;

  const double scale = std::min(static_cast<double>(dst_w) / static_cast<double>(src.width),
                                static_cast<double>(dst_h) / static_cast<double>(src.height));
  const int new_w = std::clamp(static_cast<int>(std::lround(src.width * scale)), 1, dst_w);
  const int new_h = std::clamp(static_cast<int>(std::lround(src.height * scale)), 1, dst_h);
  const int off_x = (dst_w - new_w) / 2;
  const int off_y = (dst_h - new_h) / 2;

  const float sy = static_cast<float>(src.height) / static_cast<float>(new_h);
  const float sx = static_cast<float>(src.width) / static_cast<float>(new_w);
  for (int y = 0; y < new_h; ++y) {
    const float fy =
        std::clamp((y + 0.5f) * sy - 0.5f, 0.0f, static_cast<float>(src.height - 1));
    const int y0 = static_cast<int>(std::floor(fy));
    const int y1 = std::min(y0 + 1, src.height - 1);
    const float wy = fy - static_cast<float>(y0);
    for (int x = 0; x < new_w; ++x) {
      const float fx =
          std::clamp((x + 0.5f) * sx - 0.5f, 0.0f, static_cast<float>(src.width - 1));
      const int x0 = static_cast<int>(std::floor(fx));
      const int x1 = std::min(x0 + 1, src.width - 1);
      const float wx = fx - static_cast<float>(x0);
      const size_t i00 = (static_cast<size_t>(y0) * src.width + x0) * 3u;
      const size_t i01 = (static_cast<size_t>(y0) * src.width + x1) * 3u;
      const size_t i10 = (static_cast<size_t>(y1) * src.width + x0) * 3u;
      const size_t i11 = (static_cast<size_t>(y1) * src.width + x1) * 3u;
      const size_t o = (static_cast<size_t>(y + off_y) * dst_w + (x + off_x)) * 3u;
      for (int c = 0; c < 3; ++c) {
        const float v0 = src.rgb[i00 + c] + wx * (src.rgb[i01 + c] - src.rgb[i00 + c]);
        const float v1 = src.rgb[i10 + c] + wx * (src.rgb[i11 + c] - src.rgb[i10 + c]);
        const int v = static_cast<int>(std::lround(v0 + wy * (v1 - v0)));
        canvas[o + c] = static_cast<uint8_t>(std::clamp(v, 0, 255));
      }
    }
  }
}

}  // namespace

struct Dsv41VisionEncoder::Impl {
  bool loaded = false;
  int llm_hidden = 5120;
  size_t total_bytes = 0;

  cudaStream_t stream = nullptr;
  cublasHandle_t cublas = nullptr;
  DevBuf cublas_ws;
  DevBuf weight_arena;

  uint64_t patch_w = 0, patch_b = 0;
  uint64_t norm_w = 0;
  uint64_t aligner_w1 = 0, aligner_b1 = 0;
  uint64_t aligner_w2 = 0, aligner_b2 = 0;
  BlockW blocks[kVisionLayers]{};

  // Host copies of the 3 special delimiter embeddings [llm_hidden] BF16 (~10 KB each).
  std::vector<uint16_t> image_start_h;
  std::vector<uint16_t> image_newline_h;
  std::vector<uint16_t> image_end_h;

  // Dynamic scratch buffers (grown on demand so idle VRAM stays minimal).
  DevBuf px_buf;
  DevBuf x_buf;
  DevBuf xn_buf;
  DevBuf qkv_buf;
  DevBuf att_buf;
  DevBuf y_buf;
  DevBuf mlp_mid_buf;
  DevBuf mlp_act_buf;
  DevBuf cs_buf;
  DevBuf sn_buf;
  DevBuf unfold_buf;
  DevBuf al1_buf;
  DevBuf al2_buf;

  bool ensure_scratch(size_t R, size_t L, std::string& err) {
    if (!px_buf.alloc(R * kPatchDim * 2u, err) ||
        !x_buf.alloc(R * kVisionDim * 2u, err) ||
        !xn_buf.alloc(R * kVisionDim * 2u, err) ||
        !qkv_buf.alloc(R * 3u * kVisionDim * 2u, err) ||
        !att_buf.alloc(R * kVisionDim * 2u, err) ||
        !y_buf.alloc(R * kVisionDim * 2u, err) ||
        !mlp_mid_buf.alloc(R * 2u * kInterDim * 2u, err) ||
        !mlp_act_buf.alloc(R * kInterDim * 2u, err) ||
        !cs_buf.alloc(R * kRopeDim * 4u, err) ||
        !sn_buf.alloc(R * kRopeDim * 4u, err) ||
        !unfold_buf.alloc(L * kAlignerIn * 2u, err) ||
        !al1_buf.alloc(L * static_cast<size_t>(llm_hidden) * 2u, err) ||
        !al2_buf.alloc(L * static_cast<size_t>(llm_hidden) * 2u, err)) {
      return false;
    }
    return true;
  }

  bool gemm_bf16(uint64_t a, uint64_t w, uint64_t out, int M, int N, int K,
                 std::string& err) const {
    const float alpha = 1.0f;
    const float beta = 0.0f;
    const cublasStatus_t st = cublasGemmEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
        reinterpret_cast<const void*>(w), CUDA_R_16BF, K,
        reinterpret_cast<const void*>(a), CUDA_R_16BF, K, &beta,
        reinterpret_cast<void*>(out), CUDA_R_16BF, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (st != CUBLAS_STATUS_SUCCESS) {
      err = "Dsv41Vision cublasGemmEx failed (" + std::to_string(static_cast<int>(st)) + ")";
      return false;
    }
    return true;
  }
};

Dsv41VisionEncoder::Dsv41VisionEncoder() : impl_(std::make_unique<Impl>()) {}
Dsv41VisionEncoder::~Dsv41VisionEncoder() { unload(); }

void Dsv41VisionEncoder::unload() {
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
  impl_->qkv_buf.free();
  impl_->att_buf.free();
  impl_->y_buf.free();
  impl_->mlp_mid_buf.free();
  impl_->mlp_act_buf.free();
  impl_->cs_buf.free();
  impl_->sn_buf.free();
  impl_->unfold_buf.free();
  impl_->al1_buf.free();
  impl_->al2_buf.free();
  impl_->image_start_h.clear();
  impl_->image_newline_h.clear();
  impl_->image_end_h.clear();
  impl_->loaded = false;
  impl_->total_bytes = 0;
}

bool Dsv41VisionEncoder::is_loaded() const { return impl_ && impl_->loaded; }
size_t Dsv41VisionEncoder::device_bytes() const { return impl_ ? impl_->total_bytes : 0; }

bool Dsv41VisionEncoder::load(const bf::SafetensorsStore& store, int llm_hidden,
                              std::string& err) {
  unload();
  if (!store.find("vision.patch_embed.proj.weight")) {
    // Checkpoint has no vision tower; stay gracefully unloaded.
    return true;
  }
  impl_->llm_hidden = llm_hidden;

  struct CopyJob {
    const uint8_t* src = nullptr;
    std::vector<uint8_t> owned;
    size_t off = 0;
    size_t len = 0;
  };
  std::vector<CopyJob> jobs;
  std::vector<uint64_t*> patches;
  size_t arena_used = 0;

  auto queue_bf16 = [&](const std::string& name, size_t expected_elems, uint64_t& out) -> bool {
    const bf::TensorView* tv = store.find(name);
    if (!tv) {
      err = "dsv41 vision missing tensor: " + name;
      return false;
    }
    if (tv->dtype == bf::DType::BF16 && tv->nbytes == expected_elems * 2u) {
      const size_t off = align256(arena_used);
      arena_used = off + tv->nbytes;
      out = off;
      patches.push_back(&out);
      CopyJob j{};
      j.src = tv->data;
      j.off = off;
      j.len = tv->nbytes;
      jobs.push_back(std::move(j));
      return true;
    }
    if (tv->dtype == bf::DType::F32 && tv->nbytes == expected_elems * 4u) {
      std::vector<uint8_t> conv(expected_elems * 2u);
      const auto* f = reinterpret_cast<const float*>(tv->data);
      auto* d = reinterpret_cast<uint16_t*>(conv.data());
      for (size_t i = 0; i < expected_elems; ++i) d[i] = f32_to_bf16_rne(f[i]);
      const size_t off = align256(arena_used);
      arena_used = off + conv.size();
      out = off;
      patches.push_back(&out);
      CopyJob j{};
      j.owned = std::move(conv);
      j.src = j.owned.data();
      j.off = off;
      j.len = j.owned.size();
      jobs.push_back(std::move(j));
      return true;
    }
    err = "dsv41 vision invalid tensor dtype/size: " + name;
    return false;
  };

  auto read_host_bf16 = [&](const std::string& name, size_t expected_elems,
                            std::vector<uint16_t>& dst) -> bool {
    const bf::TensorView* tv = store.find(name);
    if (!tv) {
      err = "dsv41 vision missing delimiter tensor: " + name;
      return false;
    }
    dst.resize(expected_elems);
    if (tv->dtype == bf::DType::BF16 && tv->nbytes == expected_elems * 2u) {
      std::memcpy(dst.data(), tv->data, tv->nbytes);
      return true;
    }
    if (tv->dtype == bf::DType::F32 && tv->nbytes == expected_elems * 4u) {
      const auto* f = reinterpret_cast<const float*>(tv->data);
      for (size_t i = 0; i < expected_elems; ++i) dst[i] = f32_to_bf16_rne(f[i]);
      return true;
    }
    err = "dsv41 vision invalid delimiter dtype/size: " + name;
    return false;
  };

  const size_t H = static_cast<size_t>(llm_hidden);
  if (!queue_bf16("vision.patch_embed.proj.weight", kVisionDim * kPatchDim, impl_->patch_w) ||
      !queue_bf16("vision.patch_embed.proj.bias", kVisionDim, impl_->patch_b) ||
      !queue_bf16("vision.norm.weight", kVisionDim, impl_->norm_w) ||
      !queue_bf16("aligner.w1.weight", H * kAlignerIn, impl_->aligner_w1) ||
      !queue_bf16("aligner.w1.bias", H, impl_->aligner_b1) ||
      !queue_bf16("aligner.w2.weight", H * H, impl_->aligner_w2) ||
      !queue_bf16("aligner.w2.bias", H, impl_->aligner_b2) ||
      !read_host_bf16("image_start", H, impl_->image_start_h) ||
      !read_host_bf16("image_newline", H, impl_->image_newline_h) ||
      !read_host_bf16("image_end", H, impl_->image_end_h)) {
    return false;
  }

  for (int i = 0; i < kVisionLayers; ++i) {
    const std::string p = "vision.blocks." + std::to_string(i) + ".";
    auto& b = impl_->blocks[i];
    if (!queue_bf16(p + "norm1.weight", kVisionDim, b.norm1_w) ||
        !queue_bf16(p + "attn.wqkv.weight", 3u * kVisionDim * kVisionDim, b.wqkv_w) ||
        !queue_bf16(p + "attn.wqkv.bias", 3u * kVisionDim, b.wqkv_b) ||
        !queue_bf16(p + "attn.wo.weight", kVisionDim * kVisionDim, b.wo_w) ||
        !queue_bf16(p + "attn.wo.bias", kVisionDim, b.wo_b) ||
        !queue_bf16(p + "norm2.weight", kVisionDim, b.norm2_w) ||
        !queue_bf16(p + "mlp.w1.weight", 2u * kInterDim * kVisionDim, b.mlp_w1) ||
        !queue_bf16(p + "mlp.w2.weight", kVisionDim * kInterDim, b.mlp_w2)) {
      return false;
    }
  }

  if (cudaStreamCreate(&impl_->stream) != cudaSuccess) {
    err = "Dsv41Vision cudaStreamCreate failed";
    unload();
    return false;
  }
  if (cublasCreate(&impl_->cublas) != CUBLAS_STATUS_SUCCESS) {
    err = "Dsv41Vision cublasCreate failed";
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
  for (uint64_t* ptr : patches) *ptr += base;
  auto* dst_base = static_cast<uint8_t*>(impl_->weight_arena.ptr);
  for (const auto& j : jobs) {
    const cudaError_t ce =
        cudaMemcpyAsync(dst_base + j.off, j.src, j.len, cudaMemcpyHostToDevice, impl_->stream);
    if (ce != cudaSuccess) {
      err = std::string("Dsv41Vision H2D failed: ") + cudaGetErrorString(ce);
      unload();
      return false;
    }
  }
  cudaStreamSynchronize(impl_->stream);
  impl_->total_bytes = impl_->weight_arena.bytes + impl_->cublas_ws.bytes;
  impl_->loaded = true;
  std::cerr << "blackfold-dsv41: loaded native BF16 vision tower ("
            << (impl_->weight_arena.bytes / (1024.0 * 1024.0)) << " MiB weights, 32 ViT blocks + "
            << "3x3 aligner)\n";
  return true;
}

bool Dsv41VisionEncoder::encode_image_bytes(const uint8_t* data, size_t len,
                                            EncodedDsv41Image& out, std::string& err) {
  if (!is_loaded()) {
    err = "DeepSeek-V4.1 vision tower is not loaded";
    return false;
  }
  bf::DecodedImageRgb raw_img;
  if (!bf::decode_image_to_rgb(data, len, raw_img, err)) return false;

  int n_llm_h = 0, n_llm_w = 0, best_h = 0, best_w = 0;
  plan_image_grid(raw_img.width, raw_img.height, n_llm_h, n_llm_w, best_h, best_w);
  const int n_vit_h = best_h / kPatch;
  const int n_vit_w = best_w / kPatch;
  const size_t R = static_cast<size_t>(n_vit_h) * n_vit_w;
  const size_t L = static_cast<size_t>(n_llm_h) * n_llm_w;

  std::vector<uint8_t> canvas;
  resize_and_pad_rgb(raw_img, best_w, best_h, canvas);

  // Pack patches: [n_vit_h * n_vit_w, 3, 14, 14] normalized (x/255 - 0.5)/0.5 -> BF16.
  std::vector<uint16_t> h_patches(R * kPatchDim);
  constexpr float kScale = 2.0f / 255.0f;
  for (int ph = 0; ph < n_vit_h; ++ph) {
    for (int pw = 0; pw < n_vit_w; ++pw) {
      uint16_t* dst = h_patches.data() + (static_cast<size_t>(ph) * n_vit_w + pw) * kPatchDim;
      for (int c = 0; c < 3; ++c) {
        for (int dy = 0; dy < kPatch; ++dy) {
          const int y = ph * kPatch + dy;
          for (int dx = 0; dx < kPatch; ++dx) {
            const int x = pw * kPatch + dx;
            const uint8_t px = canvas[(static_cast<size_t>(y) * best_w + x) * 3u + c];
            const float norm = static_cast<float>(px) * kScale - 1.0f;
            dst[c * (kPatch * kPatch) + dy * kPatch + dx] = f32_to_bf16_rne(norm);
          }
        }
      }
    }
  }

  // Build 2D RoPE cos/sin tables [R, 32]: first 16 = hpos * inv_freq, next 16 = wpos * inv_freq.
  constexpr int kHalfRope = kRopeDim / 2;  // 16
  float inv_freq[kHalfRope]{};
  for (int i = 0; i < kHalfRope; ++i) {
    inv_freq[i] = 1.0f / std::pow(kRopeTheta, static_cast<float>(2 * i) / static_cast<float>(kRopeDim));
  }
  std::vector<float> h_cos(R * kRopeDim);
  std::vector<float> h_sin(R * kRopeDim);
  for (int ph = 0; ph < n_vit_h; ++ph) {
    for (int pw = 0; pw < n_vit_w; ++pw) {
      const size_t row = static_cast<size_t>(ph) * n_vit_w + pw;
      float* rc = h_cos.data() + row * kRopeDim;
      float* rs = h_sin.data() + row * kRopeDim;
      for (int i = 0; i < kHalfRope; ++i) {
        const float ah = static_cast<float>(ph) * inv_freq[i];
        rc[i] = std::cos(ah);
        rs[i] = std::sin(ah);
        const float aw = static_cast<float>(pw) * inv_freq[i];
        rc[kHalfRope + i] = std::cos(aw);
        rs[kHalfRope + i] = std::sin(aw);
      }
    }
  }

  if (!impl_->ensure_scratch(R, L, err)) return false;

  auto* s = impl_->stream;
  if (cudaMemcpyAsync(impl_->px_buf.ptr, h_patches.data(), h_patches.size() * 2u,
                      cudaMemcpyHostToDevice, s) != cudaSuccess ||
      cudaMemcpyAsync(impl_->cs_buf.ptr, h_cos.data(), h_cos.size() * 4u,
                      cudaMemcpyHostToDevice, s) != cudaSuccess ||
      cudaMemcpyAsync(impl_->sn_buf.ptr, h_sin.data(), h_sin.size() * 4u,
                      cudaMemcpyHostToDevice, s) != cudaSuccess) {
    err = "Dsv41Vision H2D input copy failed";
    return false;
  }

  // 1. PatchEmbed: [R, 588] -> [R, 1024] + bias
  if (!impl_->gemm_bf16(impl_->px_buf.addr(), impl_->patch_w, impl_->x_buf.addr(),
                        static_cast<int>(R), kVisionDim, kPatchDim, err)) {
    return false;
  }
  {
    dim3 g(static_cast<uint32_t>(R), static_cast<uint32_t>((kVisionDim + 255) / 256));
    dsv41v_bias_kernel<<<g, 256, 0, s>>>(reinterpret_cast<__nv_bfloat16*>(impl_->x_buf.ptr),
                                         reinterpret_cast<const __nv_bfloat16*>(impl_->patch_b),
                                         kVisionDim, 0);
  }

  // 2. 32 ViT blocks
  const dim3 g_qkv(static_cast<uint32_t>(R), static_cast<uint32_t>((3 * kVisionDim + 255) / 256));
  const dim3 g_dim(static_cast<uint32_t>(R), static_cast<uint32_t>((kVisionDim + 255) / 256));
  const dim3 g_inter(static_cast<uint32_t>(R), static_cast<uint32_t>((kInterDim + 255) / 256));
  const dim3 g_attn(static_cast<uint32_t>(kVisionHeads), static_cast<uint32_t>(R));

  for (int i = 0; i < kVisionLayers; ++i) {
    const auto& b = impl_->blocks[i];

    // Attention branch
    dsv41v_rmsnorm_kernel<<<static_cast<uint32_t>(R), 256, 0, s>>>(
        reinterpret_cast<const __nv_bfloat16*>(impl_->x_buf.ptr),
        reinterpret_cast<const __nv_bfloat16*>(b.norm1_w),
        reinterpret_cast<__nv_bfloat16*>(impl_->xn_buf.ptr), kVisionDim, kRmsEps);

    if (!impl_->gemm_bf16(impl_->xn_buf.addr(), b.wqkv_w, impl_->qkv_buf.addr(),
                          static_cast<int>(R), 3 * kVisionDim, kVisionDim, err)) {
      return false;
    }
    dsv41v_bias_kernel<<<g_qkv, 256, 0, s>>>(reinterpret_cast<__nv_bfloat16*>(impl_->qkv_buf.ptr),
                                             reinterpret_cast<const __nv_bfloat16*>(b.wqkv_b),
                                             3 * kVisionDim, 0);
    dsv41v_rope_kernel<<<static_cast<uint32_t>(R), 256, 0, s>>>(
        reinterpret_cast<__nv_bfloat16*>(impl_->qkv_buf.ptr),
        reinterpret_cast<const float*>(impl_->cs_buf.ptr),
        reinterpret_cast<const float*>(impl_->sn_buf.ptr));
    dsv41v_attn_kernel<<<g_attn, 128, 0, s>>>(
        reinterpret_cast<const __nv_bfloat16*>(impl_->qkv_buf.ptr),
        reinterpret_cast<__nv_bfloat16*>(impl_->att_buf.ptr), static_cast<int>(R));

    if (!impl_->gemm_bf16(impl_->att_buf.addr(), b.wo_w, impl_->y_buf.addr(),
                          static_cast<int>(R), kVisionDim, kVisionDim, err)) {
      return false;
    }
    dsv41v_resid_add_kernel<<<g_dim, 256, 0, s>>>(
        reinterpret_cast<__nv_bfloat16*>(impl_->x_buf.ptr),
        reinterpret_cast<const __nv_bfloat16*>(impl_->y_buf.ptr),
        reinterpret_cast<const __nv_bfloat16*>(b.wo_b), kVisionDim);

    // MLP branch (SwiGLU, no bias)
    dsv41v_rmsnorm_kernel<<<static_cast<uint32_t>(R), 256, 0, s>>>(
        reinterpret_cast<const __nv_bfloat16*>(impl_->x_buf.ptr),
        reinterpret_cast<const __nv_bfloat16*>(b.norm2_w),
        reinterpret_cast<__nv_bfloat16*>(impl_->xn_buf.ptr), kVisionDim, kRmsEps);

    if (!impl_->gemm_bf16(impl_->xn_buf.addr(), b.mlp_w1, impl_->mlp_mid_buf.addr(),
                          static_cast<int>(R), 2 * kInterDim, kVisionDim, err)) {
      return false;
    }
    dsv41v_swiglu_kernel<<<g_inter, 256, 0, s>>>(
        reinterpret_cast<const __nv_bfloat16*>(impl_->mlp_mid_buf.ptr),
        reinterpret_cast<__nv_bfloat16*>(impl_->mlp_act_buf.ptr), kInterDim);

    if (!impl_->gemm_bf16(impl_->mlp_act_buf.addr(), b.mlp_w2, impl_->y_buf.addr(),
                          static_cast<int>(R), kVisionDim, kInterDim, err)) {
      return false;
    }
    dsv41v_resid_add_kernel<<<g_dim, 256, 0, s>>>(
        reinterpret_cast<__nv_bfloat16*>(impl_->x_buf.ptr),
        reinterpret_cast<const __nv_bfloat16*>(impl_->y_buf.ptr), nullptr, kVisionDim);
  }

  // 3. Final ViT RMSNorm
  dsv41v_rmsnorm_kernel<<<static_cast<uint32_t>(R), 256, 0, s>>>(
      reinterpret_cast<const __nv_bfloat16*>(impl_->x_buf.ptr),
      reinterpret_cast<const __nv_bfloat16*>(impl_->norm_w),
      reinterpret_cast<__nv_bfloat16*>(impl_->xn_buf.ptr), kVisionDim, kRmsEps);

  // 4. 3x3 Aligner: unfold -> w1 + b1 + GELU -> w2 + b2
  dsv41v_unfold3x3_kernel<<<static_cast<uint32_t>(L), 256, 0, s>>>(
      reinterpret_cast<const __nv_bfloat16*>(impl_->xn_buf.ptr),
      reinterpret_cast<__nv_bfloat16*>(impl_->unfold_buf.ptr), n_vit_h, n_vit_w, n_llm_h, n_llm_w);

  const int H = impl_->llm_hidden;
  if (!impl_->gemm_bf16(impl_->unfold_buf.addr(), impl_->aligner_w1, impl_->al1_buf.addr(),
                        static_cast<int>(L), H, kAlignerIn, err)) {
    return false;
  }
  {
    const dim3 g_h(static_cast<uint32_t>(L), static_cast<uint32_t>((H + 255) / 256));
    dsv41v_bias_kernel<<<g_h, 256, 0, s>>>(reinterpret_cast<__nv_bfloat16*>(impl_->al1_buf.ptr),
                                           reinterpret_cast<const __nv_bfloat16*>(impl_->aligner_b1),
                                           H, 1);
  }
  if (!impl_->gemm_bf16(impl_->al1_buf.addr(), impl_->aligner_w2, impl_->al2_buf.addr(),
                        static_cast<int>(L), H, H, err)) {
    return false;
  }
  {
    const dim3 g_h(static_cast<uint32_t>(L), static_cast<uint32_t>((H + 255) / 256));
    dsv41v_bias_kernel<<<g_h, 256, 0, s>>>(reinterpret_cast<__nv_bfloat16*>(impl_->al2_buf.ptr),
                                           reinterpret_cast<const __nv_bfloat16*>(impl_->aligner_b2),
                                           H, 0);
  }

  std::vector<uint16_t> aligner_h(L * static_cast<size_t>(H));
  if (cudaMemcpyAsync(aligner_h.data(), impl_->al2_buf.ptr, aligner_h.size() * 2u,
                      cudaMemcpyDeviceToHost, s) != cudaSuccess ||
      cudaStreamSynchronize(s) != cudaSuccess) {
    err = std::string("Dsv41Vision D2H/sync failed: ") + cudaGetErrorString(cudaGetLastError());
    return false;
  }

  // 5. Assemble complete image span:
  //    [IMAGE_START] + ([IMAGE] * n_llm_w + [IMAGE_NEW_LINE]) * n_llm_h + [IMAGE_END]
  const int n_tok = num_image_tokens(n_llm_h, n_llm_w);
  out.n_vit_h = n_vit_h;
  out.n_vit_w = n_vit_w;
  out.n_llm_h = n_llm_h;
  out.n_llm_w = n_llm_w;
  out.num_tokens = n_tok;
  out.embeds_bf16.resize(static_cast<size_t>(n_tok) * static_cast<size_t>(H));

  size_t dst_row = 0;
  auto put_row = [&](const uint16_t* src_row) {
    std::memcpy(out.embeds_bf16.data() + dst_row * static_cast<size_t>(H), src_row,
                static_cast<size_t>(H) * 2u);
    ++dst_row;
  };
  put_row(impl_->image_start_h.data());
  for (int lh = 0; lh < n_llm_h; ++lh) {
    for (int lw = 0; lw < n_llm_w; ++lw) {
      const size_t l = static_cast<size_t>(lh) * n_llm_w + lw;
      put_row(aligner_h.data() + l * static_cast<size_t>(H));
    }
    put_row(impl_->image_newline_h.data());
  }
  put_row(impl_->image_end_h.data());
  return true;
}

}  // namespace bf::dsv41
