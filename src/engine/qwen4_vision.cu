#include "blackfold/qwen4_vision.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "blackfold/safetensors.hpp"

namespace bf {
namespace {

constexpr int kVisDepth = 27;
constexpr int kVisHidden = 1152;
constexpr int kVisHeads = 16;
constexpr int kVisHeadDim = 72;  // 1152 / 16
constexpr int kVisInter = 4304;
constexpr int kVisPatchDim = 1536;  // 3 * 2 * 16 * 16
constexpr int kVisPosGrid = 48;     // sqrt(2304)
constexpr int kVisMergeIn = 4608;   // 4 * 1152
constexpr int kVisOutHidden = 2048;
constexpr float kVisEps = 1e-6f;
constexpr float kVisRopeTheta = 10000.0f;

__device__ __forceinline__ float v_bf2f(uint16_t u) {
  __nv_bfloat16 b;
  memcpy(&b, &u, sizeof(b));
  return __bfloat162float(b);
}

__device__ __forceinline__ uint16_t v_f2bf(float f) {
  __nv_bfloat16 b = __float2bfloat16(f);
  uint16_t u;
  memcpy(&u, &b, sizeof(u));
  return u;
}

// Add patch_embed bias + bilinearly interpolated 48x48 pos_embed.
__global__ void vis_add_bias_pos_kernel(uint16_t* __restrict__ x, const uint16_t* __restrict__ bias,
                                        const uint16_t* __restrict__ pos_embed,
                                        const int32_t* __restrict__ patch_rc, int N, int gh, int gw) {
  const int p = blockIdx.y;
  const int d = blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= N || d >= kVisHidden) return;

  const int gr = patch_rc[p * 2 + 0];
  const int gc = patch_rc[p * 2 + 1];
  const float fy = (gh > 1) ? (static_cast<float>(gr) * static_cast<float>(kVisPosGrid - 1) /
                               static_cast<float>(gh - 1))
                            : 0.0f;
  const float fx = (gw > 1) ? (static_cast<float>(gc) * static_cast<float>(kVisPosGrid - 1) /
                               static_cast<float>(gw - 1))
                            : 0.0f;
  const int y0 = min(static_cast<int>(floorf(fy)), kVisPosGrid - 1);
  const int y1 = min(y0 + 1, kVisPosGrid - 1);
  const int x0 = min(static_cast<int>(floorf(fx)), kVisPosGrid - 1);
  const int x1 = min(x0 + 1, kVisPosGrid - 1);
  const float wy = fy - static_cast<float>(y0);
  const float wx = fx - static_cast<float>(x0);

  const float p00 = v_bf2f(pos_embed[(y0 * kVisPosGrid + x0) * kVisHidden + d]);
  const float p01 = v_bf2f(pos_embed[(y0 * kVisPosGrid + x1) * kVisHidden + d]);
  const float p10 = v_bf2f(pos_embed[(y1 * kVisPosGrid + x0) * kVisHidden + d]);
  const float p11 = v_bf2f(pos_embed[(y1 * kVisPosGrid + x1) * kVisHidden + d]);
  const float pe = (p00 * (1.0f - wx) + p01 * wx) * (1.0f - wy) +
                   (p10 * (1.0f - wx) + p11 * wx) * wy;

  const float v = v_bf2f(x[p * kVisHidden + d]) + v_bf2f(bias[d]) + pe;
  x[p * kVisHidden + d] = v_f2bf(v);
}

// Standard LayerNorm over [N, D]. One block per row.
__global__ void vis_layernorm_kernel(const uint16_t* __restrict__ x, const uint16_t* __restrict__ w,
                                     const uint16_t* __restrict__ b, uint16_t* __restrict__ out,
                                     int N, int D) {
  const int r = blockIdx.x;
  if (r >= N) return;
  const uint16_t* xr = x + static_cast<size_t>(r) * D;
  uint16_t* yr = out + static_cast<size_t>(r) * D;

  __shared__ float s_sum[8];
  __shared__ float s_sq[8];

  float sum = 0.0f;
  for (int d = threadIdx.x; d < D; d += blockDim.x) sum += v_bf2f(xr[d]);
  for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xFFFFFFFFu, sum, off);
  if ((threadIdx.x & 31) == 0) s_sum[threadIdx.x >> 5] = sum;
  __syncthreads();
  if (threadIdx.x == 0) {
    float t = 0.0f;
    for (int i = 0; i < (blockDim.x >> 5); ++i) t += s_sum[i];
    s_sum[0] = t / static_cast<float>(D);
  }
  __syncthreads();
  const float mean = s_sum[0];

  float sq = 0.0f;
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    const float v = v_bf2f(xr[d]) - mean;
    sq += v * v;
  }
  for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
  if ((threadIdx.x & 31) == 0) s_sq[threadIdx.x >> 5] = sq;
  __syncthreads();
  if (threadIdx.x == 0) {
    float t = 0.0f;
    for (int i = 0; i < (blockDim.x >> 5); ++i) t += s_sq[i];
    s_sq[0] = rsqrtf(t / static_cast<float>(D) + kVisEps);
  }
  __syncthreads();
  const float inv = s_sq[0];

  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    const float v = (v_bf2f(xr[d]) - mean) * inv * v_bf2f(w[d]) + v_bf2f(b[d]);
    yr[d] = v_f2bf(v);
  }
}

// Add QKV bias and apply 2D Vision RoPE in-place to Q and K in qkv [N, 3, H=16, D=72].
__global__ void vis_qkv_bias_rope_kernel(uint16_t* __restrict__ qkv, const uint16_t* __restrict__ bias,
                                         const int32_t* __restrict__ patch_rc, int N) {
  const int p = blockIdx.y;
  const int h = blockIdx.x;
  const int d = threadIdx.x;  // 0..35 (handles d and d+36)
  if (p >= N || h >= kVisHeads || d >= 36) return;

  const int gr = patch_rc[p * 2 + 0];
  const int gc = patch_rc[p * 2 + 1];
  const int fi = (d < 18) ? d : (d - 18);
  const float coord = static_cast<float>((d < 18) ? gr : gc);
  const float inv_freq = 1.0f / powf(kVisRopeTheta, static_cast<float>(2 * fi) / 36.0f);
  const float ang = coord * inv_freq;
  const float cv = cosf(ang);
  const float sv = sinf(ang);

  const size_t base = static_cast<size_t>(p) * 3 * kVisHidden;
  // Q (slot 0) and K (slot 1): bias + 2D RoPE
  for (int qk = 0; qk < 2; ++qk) {
    const size_t off0 = static_cast<size_t>(qk) * kVisHidden + h * kVisHeadDim + d;
    const size_t off1 = off0 + 36;
    const float x0 = v_bf2f(qkv[base + off0]) + v_bf2f(bias[off0]);
    const float x1 = v_bf2f(qkv[base + off1]) + v_bf2f(bias[off1]);
    qkv[base + off0] = v_f2bf(x0 * cv - x1 * sv);
    qkv[base + off1] = v_f2bf(x1 * cv + x0 * sv);
  }
  // V (slot 2): bias only
  {
    const size_t off0 = 2u * kVisHidden + h * kVisHeadDim + d;
    const size_t off1 = off0 + 36;
    qkv[base + off0] = v_f2bf(v_bf2f(qkv[base + off0]) + v_bf2f(bias[off0]));
    qkv[base + off1] = v_f2bf(v_bf2f(qkv[base + off1]) + v_bf2f(bias[off1]));
  }
}

// Bidirectional multi-head self-attention with online softmax (no O(N^2) buffer).
// One block per (head, query_patch), 128 threads.
__global__ void vis_attn_kernel(const uint16_t* __restrict__ qkv, uint16_t* __restrict__ out, int N) {
  const int h = blockIdx.x;
  const int qi = blockIdx.y;
  if (h >= kVisHeads || qi >= N) return;

  __shared__ float s_q[kVisHeadDim];
  __shared__ float s_out[kVisHeadDim];
  __shared__ float s_score[128];
  __shared__ float s_max;
  __shared__ float s_sum;

  const size_t q_off = static_cast<size_t>(qi) * 3 * kVisHidden + h * kVisHeadDim;
  if (threadIdx.x < kVisHeadDim) {
    s_q[threadIdx.x] = v_bf2f(qkv[q_off + threadIdx.x]);
    s_out[threadIdx.x] = 0.0f;
  }
  if (threadIdx.x == 0) {
    s_max = -1e30f;
    s_sum = 0.0f;
  }
  __syncthreads();

  const float scale = rsqrtf(static_cast<float>(kVisHeadDim));
  constexpr int kTile = 128;

  for (int k0 = 0; k0 < N; k0 += kTile) {
    const int ki = k0 + threadIdx.x;
    float sc = -1e30f;
    if (ki < N) {
      const size_t k_off = static_cast<size_t>(ki) * 3 * kVisHidden + kVisHidden + h * kVisHeadDim;
      float dot = 0.0f;
#pragma unroll 4
      for (int d = 0; d < kVisHeadDim; ++d) {
        dot = fmaf(s_q[d], v_bf2f(qkv[k_off + d]), dot);
      }
      sc = dot * scale;
    }
    s_score[threadIdx.x] = sc;
    __syncthreads();

    // Update running max/sum in thread 0 (tiny tile of 128 floats)
    __shared__ float s_alpha;
    if (threadIdx.x == 0) {
      float tmax = s_max;
      const int cnt = min(kTile, N - k0);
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

    if (threadIdx.x < kVisHeadDim) {
      const int d = threadIdx.x;
      float acc = s_out[d] * s_alpha;
      const int cnt = min(kTile, N - k0);
      for (int i = 0; i < cnt; ++i) {
        const size_t v_off =
            static_cast<size_t>(k0 + i) * 3 * kVisHidden + 2u * kVisHidden + h * kVisHeadDim + d;
        acc = fmaf(s_score[i], v_bf2f(qkv[v_off]), acc);
      }
      s_out[d] = acc;
    }
    __syncthreads();
  }

  if (threadIdx.x < kVisHeadDim) {
    const float inv = (s_sum > 0.0f) ? (1.0f / s_sum) : 0.0f;
    out[static_cast<size_t>(qi) * kVisHidden + h * kVisHeadDim + threadIdx.x] =
        v_f2bf(s_out[threadIdx.x] * inv);
  }
}

__global__ void vis_bias_residual_kernel(uint16_t* __restrict__ x, const uint16_t* __restrict__ y,
                                         const uint16_t* __restrict__ bias, int N, int D) {
  const int r = blockIdx.y;
  const int d = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= N || d >= D) return;
  const size_t idx = static_cast<size_t>(r) * D + d;
  x[idx] = v_f2bf(v_bf2f(x[idx]) + v_bf2f(y[idx]) + v_bf2f(bias[d]));
}

__global__ void vis_bias_only_kernel(uint16_t* __restrict__ y, const uint16_t* __restrict__ bias,
                                     int N, int D) {
  const int r = blockIdx.y;
  const int d = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= N || d >= D) return;
  const size_t idx = static_cast<size_t>(r) * D + d;
  y[idx] = v_f2bf(v_bf2f(y[idx]) + v_bf2f(bias[d]));
}

__global__ void vis_gelu_bias_kernel(uint16_t* __restrict__ y, const uint16_t* __restrict__ bias,
                                     int N, int D, int exact_erf) {
  const int r = blockIdx.y;
  const int d = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= N || d >= D) return;
  const size_t idx = static_cast<size_t>(r) * D + d;
  const float x = v_bf2f(y[idx]) + v_bf2f(bias[d]);
  float g = 0.0f;
  if (exact_erf) {
    g = 0.5f * x * (1.0f + erff(x * 0.7071067811865475f));
  } else {
    // gelu_pytorch_tanh
    const float k = 0.7978845608028654f;  // sqrt(2 / pi)
    g = 0.5f * x * (1.0f + tanhf(k * (x + 0.044715f * x * x * x)));
  }
  y[idx] = v_f2bf(g);
}

struct DevBuf {
  void* ptr = nullptr;
  size_t bytes = 0;

  ~DevBuf() { reset(); }
  DevBuf() = default;
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;
  DevBuf(DevBuf&& o) noexcept : ptr(o.ptr), bytes(o.bytes) {
    o.ptr = nullptr;
    o.bytes = 0;
  }
  DevBuf& operator=(DevBuf&&) = delete;

  void reset() {
    if (ptr) cudaFree(ptr);
    ptr = nullptr;
    bytes = 0;
  }

  bool ensure(size_t n) {
    if (n <= bytes && ptr) return true;
    reset();
    if (n == 0) return true;
    if (cudaMalloc(&ptr, n) != cudaSuccess) {
      ptr = nullptr;
      bytes = 0;
      return false;
    }
    bytes = n;
    return true;
  }
};

struct VisBlockWeights {
  uint16_t* norm1_w = nullptr;
  uint16_t* norm1_b = nullptr;
  uint16_t* qkv_w = nullptr;
  uint16_t* qkv_b = nullptr;
  uint16_t* proj_w = nullptr;
  uint16_t* proj_b = nullptr;
  uint16_t* norm2_w = nullptr;
  uint16_t* norm2_b = nullptr;
  uint16_t* fc1_w = nullptr;
  uint16_t* fc1_b = nullptr;
  uint16_t* fc2_w = nullptr;
  uint16_t* fc2_b = nullptr;
};

}  // namespace

struct Qwen4VisionEncoder::Impl {
  bool loaded = false;
  size_t weight_bytes = 0;
  cublasHandle_t cublas = nullptr;
  cudaStream_t stream = nullptr;

  DevBuf weights_arena;
  uint16_t* patch_w = nullptr;
  uint16_t* patch_b = nullptr;
  uint16_t* pos_embed = nullptr;
  VisBlockWeights blocks[kVisDepth]{};
  uint16_t* merge_norm_w = nullptr;
  uint16_t* merge_norm_b = nullptr;
  uint16_t* merge_fc1_w = nullptr;
  uint16_t* merge_fc1_b = nullptr;
  uint16_t* merge_fc2_w = nullptr;
  uint16_t* merge_fc2_b = nullptr;

  // Dynamic per-image scratch buffers (grown on demand)
  DevBuf d_patches;
  DevBuf d_rc;
  DevBuf d_x;
  DevBuf d_norm;
  DevBuf d_qkv;
  DevBuf d_attn;
  DevBuf d_mlp;
  DevBuf d_merge1;
  DevBuf d_out;

  ~Impl() {
    if (cublas) cublasDestroy(cublas);
    if (stream) cudaStreamDestroy(stream);
  }

  // Row-major C[M, N] = A[M, K] * B[N, K]^T using column-major cuBLAS:
  // C_col[N, M] = B_col[K, N]^T * A_col[K, M]
  bool gemm_bf16(const uint16_t* A, const uint16_t* B, uint16_t* C, int M, int N, int K,
                 std::string& err) {
    const float alpha = 1.0f;
    const float beta = 0.0f;
    cublasStatus_t st = cublasGemmEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha, B, CUDA_R_16BF, K, A, CUDA_R_16BF, K,
        &beta, C, CUDA_R_16BF, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (st != CUBLAS_STATUS_SUCCESS) {
      err = "vision cublasGemmEx failed (rc=" + std::to_string(static_cast<int>(st)) + ")";
      return false;
    }
    return true;
  }
};

Qwen4VisionEncoder::Qwen4VisionEncoder() : impl_(std::make_unique<Impl>()) {}
Qwen4VisionEncoder::~Qwen4VisionEncoder() = default;

bool Qwen4VisionEncoder::is_loaded() const { return impl_->loaded; }
size_t Qwen4VisionEncoder::device_bytes() const { return impl_->weight_bytes; }

bool Qwen4VisionEncoder::load(const SafetensorsStore& store, std::string& err) {
  const TensorView* patch_w = store.find("model.visual.patch_embed.proj.weight");
  if (!patch_w) {
    impl_->loaded = false;
    return true;  // text-only checkpoint without visual tower
  }

  struct Item {
    const TensorView* tv;
    uint16_t** dst;
    size_t offset;
  };
  std::vector<Item> items;
  size_t total = 0;
  auto add = [&](const std::string& name, uint16_t** dst) -> bool {
    const TensorView* tv = store.find(name);
    if (!tv || tv->dtype != DType::BF16) {
      err = "vision tensor missing or non-BF16: " + name;
      return false;
    }
    total = (total + 255u) & ~size_t(255u);
    items.push_back({tv, dst, total});
    total += tv->nbytes;
    return true;
  };

  if (!add("model.visual.patch_embed.proj.weight", &impl_->patch_w) ||
      !add("model.visual.patch_embed.proj.bias", &impl_->patch_b) ||
      !add("model.visual.pos_embed.weight", &impl_->pos_embed)) {
    return false;
  }
  for (int i = 0; i < kVisDepth; ++i) {
    const std::string p = "model.visual.blocks." + std::to_string(i) + ".";
    auto& b = impl_->blocks[i];
    if (!add(p + "norm1.weight", &b.norm1_w) || !add(p + "norm1.bias", &b.norm1_b) ||
        !add(p + "attn.qkv.weight", &b.qkv_w) || !add(p + "attn.qkv.bias", &b.qkv_b) ||
        !add(p + "attn.proj.weight", &b.proj_w) || !add(p + "attn.proj.bias", &b.proj_b) ||
        !add(p + "norm2.weight", &b.norm2_w) || !add(p + "norm2.bias", &b.norm2_b) ||
        !add(p + "mlp.linear_fc1.weight", &b.fc1_w) || !add(p + "mlp.linear_fc1.bias", &b.fc1_b) ||
        !add(p + "mlp.linear_fc2.weight", &b.fc2_w) || !add(p + "mlp.linear_fc2.bias", &b.fc2_b)) {
      return false;
    }
  }
  if (!add("model.visual.merger.norm.weight", &impl_->merge_norm_w) ||
      !add("model.visual.merger.norm.bias", &impl_->merge_norm_b) ||
      !add("model.visual.merger.linear_fc1.weight", &impl_->merge_fc1_w) ||
      !add("model.visual.merger.linear_fc1.bias", &impl_->merge_fc1_b) ||
      !add("model.visual.merger.linear_fc2.weight", &impl_->merge_fc2_w) ||
      !add("model.visual.merger.linear_fc2.bias", &impl_->merge_fc2_b)) {
    return false;
  }

  if (cudaStreamCreate(&impl_->stream) != cudaSuccess) {
    err = "vision cudaStreamCreate failed";
    return false;
  }
  if (cublasCreate(&impl_->cublas) != CUBLAS_STATUS_SUCCESS ||
      cublasSetStream(impl_->cublas, impl_->stream) != CUBLAS_STATUS_SUCCESS) {
    err = "vision cublasCreate failed";
    return false;
  }

  if (!impl_->weights_arena.ensure(total)) {
    err = "vision weight arena cudaMalloc failed";
    return false;
  }

  auto* base = static_cast<uint8_t*>(impl_->weights_arena.ptr);
  for (const auto& it : items) {
    uint8_t* dst = base + it.offset;
    if (cudaMemcpyAsync(dst, it.tv->data, it.tv->nbytes, cudaMemcpyHostToDevice, impl_->stream) !=
        cudaSuccess) {
      err = "vision weight upload failed";
      return false;
    }
    *it.dst = reinterpret_cast<uint16_t*>(dst);
  }
  if (cudaStreamSynchronize(impl_->stream) != cudaSuccess) {
    err = "vision weight upload sync failed";
    return false;
  }

  impl_->weight_bytes = total;
  impl_->loaded = true;
  return true;
}

bool Qwen4VisionEncoder::encode_image_bytes(const uint8_t* data, size_t len, EncodedImage& out,
                                            std::string& err) {
  if (!impl_->loaded) {
    err = "vision encoder not loaded";
    return false;
  }
  DecodedImageRgb rgb;
  if (!decode_image_to_rgb(data, len, rgb, err)) return false;

  PackedVisionPatches packed;
  if (!preprocess_qwen4_image(rgb, /*max_pixels=*/1048576, packed, err)) return false;

  const int N = packed.grid_h * packed.grid_w;
  const int M = packed.merged_h * packed.merged_w;

  if (!impl_->d_patches.ensure(static_cast<size_t>(N) * kVisPatchDim * sizeof(uint16_t)) ||
      !impl_->d_rc.ensure(static_cast<size_t>(N) * 2u * sizeof(int32_t)) ||
      !impl_->d_x.ensure(static_cast<size_t>(N) * kVisHidden * sizeof(uint16_t)) ||
      !impl_->d_norm.ensure(static_cast<size_t>(N) * kVisHidden * sizeof(uint16_t)) ||
      !impl_->d_qkv.ensure(static_cast<size_t>(N) * 3u * kVisHidden * sizeof(uint16_t)) ||
      !impl_->d_attn.ensure(static_cast<size_t>(N) * kVisHidden * sizeof(uint16_t)) ||
      !impl_->d_mlp.ensure(static_cast<size_t>(N) * kVisInter * sizeof(uint16_t)) ||
      !impl_->d_merge1.ensure(static_cast<size_t>(M) * kVisMergeIn * sizeof(uint16_t)) ||
      !impl_->d_out.ensure(static_cast<size_t>(M) * kVisOutHidden * sizeof(uint16_t))) {
    err = "vision scratch allocation failed";
    return false;
  }

  cudaStream_t st = impl_->stream;
  cudaMemcpyAsync(impl_->d_patches.ptr, packed.patches_bf16.data(),
                  packed.patches_bf16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, st);
  cudaMemcpyAsync(impl_->d_rc.ptr, packed.patch_rc.data(), packed.patch_rc.size() * sizeof(int32_t),
                  cudaMemcpyHostToDevice, st);

  auto* d_x = static_cast<uint16_t*>(impl_->d_x.ptr);
  auto* d_norm = static_cast<uint16_t*>(impl_->d_norm.ptr);
  auto* d_qkv = static_cast<uint16_t*>(impl_->d_qkv.ptr);
  auto* d_attn = static_cast<uint16_t*>(impl_->d_attn.ptr);
  auto* d_mlp = static_cast<uint16_t*>(impl_->d_mlp.ptr);
  auto* d_merge1 = static_cast<uint16_t*>(impl_->d_merge1.ptr);
  auto* d_out = static_cast<uint16_t*>(impl_->d_out.ptr);
  const auto* d_rc = static_cast<const int32_t*>(impl_->d_rc.ptr);

  // 1. Patch embed + bias + bilinear pos_embed
  if (!impl_->gemm_bf16(static_cast<const uint16_t*>(impl_->d_patches.ptr), impl_->patch_w, d_x, N,
                        kVisHidden, kVisPatchDim, err)) {
    return false;
  }
  vis_add_bias_pos_kernel<<<dim3((kVisHidden + 255) / 256, N), 256, 0, st>>>(
      d_x, impl_->patch_b, impl_->pos_embed, d_rc, N, packed.grid_h, packed.grid_w);

  // 2. 27 ViT blocks
  for (int i = 0; i < kVisDepth; ++i) {
    const auto& b = impl_->blocks[i];
    vis_layernorm_kernel<<<N, 256, 0, st>>>(d_x, b.norm1_w, b.norm1_b, d_norm, N, kVisHidden);
    if (!impl_->gemm_bf16(d_norm, b.qkv_w, d_qkv, N, 3 * kVisHidden, kVisHidden, err)) return false;
    vis_qkv_bias_rope_kernel<<<dim3(kVisHeads, N), 36, 0, st>>>(d_qkv, b.qkv_b, d_rc, N);
    vis_attn_kernel<<<dim3(kVisHeads, N), 128, 0, st>>>(d_qkv, d_attn, N);
    if (!impl_->gemm_bf16(d_attn, b.proj_w, d_norm, N, kVisHidden, kVisHidden, err)) return false;
    vis_bias_residual_kernel<<<dim3((kVisHidden + 255) / 256, N), 256, 0, st>>>(
        d_x, d_norm, b.proj_b, N, kVisHidden);

    vis_layernorm_kernel<<<N, 256, 0, st>>>(d_x, b.norm2_w, b.norm2_b, d_norm, N, kVisHidden);
    if (!impl_->gemm_bf16(d_norm, b.fc1_w, d_mlp, N, kVisInter, kVisHidden, err)) return false;
    vis_gelu_bias_kernel<<<dim3((kVisInter + 255) / 256, N), 256, 0, st>>>(d_mlp, b.fc1_b, N,
                                                                            kVisInter, /*exact=*/0);
    if (!impl_->gemm_bf16(d_mlp, b.fc2_w, d_norm, N, kVisHidden, kVisInter, err)) return false;
    vis_bias_residual_kernel<<<dim3((kVisHidden + 255) / 256, N), 256, 0, st>>>(
        d_x, d_norm, b.fc2_b, N, kVisHidden);
  }

  // 3. 2x2 Spatial Patch Merger (norm per-patch [N, 1152] -> view [M, 4608] -> FC1 -> GELU -> FC2 [M, 2048])
  vis_layernorm_kernel<<<N, 256, 0, st>>>(d_x, impl_->merge_norm_w, impl_->merge_norm_b, d_norm, N,
                                          kVisHidden);
  if (!impl_->gemm_bf16(d_norm, impl_->merge_fc1_w, d_merge1, M, kVisMergeIn, kVisMergeIn, err)) {
    return false;
  }
  vis_gelu_bias_kernel<<<dim3((kVisMergeIn + 255) / 256, M), 256, 0, st>>>(
      d_merge1, impl_->merge_fc1_b, M, kVisMergeIn, /*exact=*/1);
  if (!impl_->gemm_bf16(d_merge1, impl_->merge_fc2_w, d_out, M, kVisOutHidden, kVisMergeIn, err)) {
    return false;
  }
  vis_bias_only_kernel<<<dim3((kVisOutHidden + 255) / 256, M), 256, 0, st>>>(
      d_out, impl_->merge_fc2_b, M, kVisOutHidden);

  out.grid_h = packed.grid_h;
  out.grid_w = packed.grid_w;
  out.merged_h = packed.merged_h;
  out.merged_w = packed.merged_w;
  out.embeds_bf16.resize(static_cast<size_t>(M) * kVisOutHidden);
  cudaMemcpyAsync(out.embeds_bf16.data(), d_out, out.embeds_bf16.size() * sizeof(uint16_t),
                  cudaMemcpyDeviceToHost, st);
  if (cudaStreamSynchronize(st) != cudaSuccess) {
    err = "vision encoder cudaStreamSynchronize failed";
    return false;
  }
  return true;
}

}  // namespace bf
