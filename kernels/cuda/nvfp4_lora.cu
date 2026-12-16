// Native Packed-NVFP4 LoRA Serving & Post-Training CUDA Kernels.
//
// Zero BF16 base-weight unpacking in global VRAM:
//   - launch_lora_add_bf16:            y += scale * (x @ A^T) @ B^T
//   - launch_nvfp4_backward_dx_f32:    dX = dY @ W_nvfp4 directly from packed E2M1 + E4M3 scales
//   - launch_lora_backward_f32:        dA, dB, and dX += scale * (dY @ B) @ A
//   - launch_chunked_ce_loss_grad:     O(chunk_rows * vocab) cross-entropy + dH
//   - launch_adamw_step_f32:           Fused AdamW with optional BF16 inference shadow sync
#include "blackfold/nvfp4_lora.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "blackfold/qwen4_prefill_kernels.hpp"
#include "qwen4_ops.cuh"

namespace bf::qwen4 {
namespace {

using namespace dev;

constexpr int kInvalid = static_cast<int>(cudaErrorInvalidValue);

inline int last_error() { return static_cast<int>(cudaGetLastError()); }
inline unsigned blocks_for(long long n, int threads) {
  return static_cast<unsigned>((n + threads - 1) / threads);
}

inline size_t align256(size_t n) { return (n + 255u) & ~size_t{255}; }

__device__ __forceinline__ float lora_e2m1_to_f(uint32_t nib) {
  static constexpr float kLut[16] = {
      0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
      -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
  };
  return kLut[nib & 0x0Fu];
}

// =============================================================================================
// 1. Serving / Forward LoRA Delta: y_bf16 += scale * (x_bf16 @ A^T) @ B^T
// =============================================================================================
// Pass 1: h_f32[rows, R] = x_bf16[rows, K] @ A_bf16[R, K]^T
// Grid: dim3(blocks_for(R, 8), rows), Block: 256 (8 warps, 1 warp per rank output).
__global__ void __launch_bounds__(256) lora_proj_a_bf16_kernel(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ a, float* __restrict__ h,
    int rows, int K, int R) {
  const int row = blockIdx.y;
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r = blockIdx.x * 8 + wid;
  if (row >= rows || r >= R) return;

  const uint16_t* xr = x + static_cast<long long>(row) * K;
  const uint16_t* ar = a + static_cast<long long>(r) * K;
  float acc = 0.0f;
  for (int k = lane; k < K; k += 32) {
    acc = __fmaf_rn(bf2f(xr[k]), bf2f(__ldg(ar + k)), acc);
  }
  acc = warp_sum(acc);
  if (lane == 0) {
    h[static_cast<long long>(row) * R + r] = acc;
  }
}

// Pass 2: y_bf16[rows, N] += scale * (h_f32[rows, R] @ B_bf16[N, R]^T)
// Grid: dim3(blocks_for(N, 256), rows), Block: 256 (1 thread per output feature).
__global__ void __launch_bounds__(256) lora_add_b_bf16_kernel(
    const float* __restrict__ h, const uint16_t* __restrict__ b, uint16_t* __restrict__ y,
    float scale, int rows, int N, int R) {
  const int row = blockIdx.y;
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= rows || n >= N) return;

  const float* hr = h + static_cast<long long>(row) * R;
  const uint16_t* br = b + static_cast<long long>(n) * R;
  float acc = 0.0f;
  for (int r = 0; r < R; ++r) {
    acc = __fmaf_rn(hr[r], bf2f(__ldg(br + r)), acc);
  }
  const long long idx = static_cast<long long>(row) * N + n;
  y[idx] = f2bf(__fmaf_rn(acc, scale, bf2f(y[idx])));
}

// =============================================================================================
// 2. Native Packed-NVFP4 Backward dX: dX[M, K] = dY[M, N] @ dequant(W_nvfp4[N, K])
// =============================================================================================
// Never unpacks W_nvfp4 to global BF16 VRAM. Each CTA owns a [BM=16, BK=64] output tile of dX
// and streams along N in BN=32 tiles, cooperatively dequantizing packed E2M1 + E4M3 block scales
// into a tiny 8 KB SMEM tile s_W[32][64] (coalesced 32B loads along K per N row!).
constexpr int kBwdBM = 16;
constexpr int kBwdBN = 32;
constexpr int kBwdBK = 64;

template <bool kDyIsBf16>
__global__ void __launch_bounds__(256) nvfp4_backward_dx_kernel(
    const void* __restrict__ dy_ptr, const uint8_t* __restrict__ w_q,
    const uint8_t* __restrict__ w_s, float global_scale, float* __restrict__ dx, int M, int N,
    int K) {
  __shared__ float s_dy[kBwdBM][kBwdBN + 1];
  __shared__ float s_w[kBwdBN][kBwdBK + 1];

  const int m0 = blockIdx.y * kBwdBM;
  const int k0 = blockIdx.x * kBwdBK;
  const int tid = threadIdx.x;
  // 256 threads arranged as 8 row-groups (each handles 2 M-rows) x 32 col-lanes (each handles 2 K-cols)
  const int tm = tid >> 5;   // 0..7 -> m_local = tm*2 + {0, 1}
  const int tk = tid & 31;   // 0..31 -> k_local = tk*2 + {0, 1}

  float acc[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};
  const long long w_row_bytes = K >> 1;
  const long long s_row_bytes = K >> 4;

  for (int n0 = 0; n0 < N; n0 += kBwdBN) {
    // 1. Load s_dy[BM=16][BN=32] (512 floats -> 2 loads per thread)
    for (int i = tid; i < kBwdBM * kBwdBN; i += 256) {
      const int lm = i >> 5;
      const int ln = i & 31;
      const int gm = m0 + lm;
      const int gn = n0 + ln;
      float v = 0.0f;
      if (gm < M && gn < N) {
        const long long at = static_cast<long long>(gm) * N + gn;
        v = kDyIsBf16 ? bf2f(static_cast<const uint16_t*>(dy_ptr)[at])
                      : static_cast<const float*>(dy_ptr)[at];
      }
      s_dy[lm][ln] = v;
    }

    // 2. Load & on-the-fly dequant packed NVFP4 W[n0..n0+31, k0..k0+63] into s_w[32][64]
    //    32 rows x 32 packed bytes = 1024 bytes -> 4 packed bytes (8 FP4 values) per thread!
    for (int i = tid; i < kBwdBN * (kBwdBK / 2); i += 256) {
      const int ln = i >> 5;       // 0..31 (row inside BN tile)
      const int b = i & 31;        // 0..31 (packed byte index inside BK=64 tile)
      const int gn = n0 + ln;
      const int lk = b << 1;       // 0, 2, ..., 62
      const int gk = k0 + lk;
      float v0 = 0.0f, v1 = 0.0f;
      if (gn < N && gk < K) {
        const uint8_t packed = __ldg(w_q + static_cast<long long>(gn) * w_row_bytes + (gk >> 1));
        const float sc =
            e4m3_to_f_fast(__ldg(w_s + static_cast<long long>(gn) * s_row_bytes + (gk >> 4)));
        v0 = lora_e2m1_to_f(packed & 0x0Fu) * sc;
        v1 = lora_e2m1_to_f((packed >> 4) & 0x0Fu) * sc;
      }
      s_w[ln][lk + 0] = v0;
      s_w[ln][lk + 1] = v1;
    }
    __syncthreads();

    // 3. Accumulate [2 x 2] outer products across BN=32
    const int lm0 = tm * 2;
    const int lk0 = tk * 2;
#pragma unroll 4
    for (int ln = 0; ln < kBwdBN; ++ln) {
      const float d0 = s_dy[lm0 + 0][ln];
      const float d1 = s_dy[lm0 + 1][ln];
      const float w0 = s_w[ln][lk0 + 0];
      const float w1 = s_w[ln][lk0 + 1];
      acc[0][0] = __fmaf_rn(d0, w0, acc[0][0]);
      acc[0][1] = __fmaf_rn(d0, w1, acc[0][1]);
      acc[1][0] = __fmaf_rn(d1, w0, acc[1][0]);
      acc[1][1] = __fmaf_rn(d1, w1, acc[1][1]);
    }
    __syncthreads();
  }

  const int gm0 = m0 + tm * 2;
  const int gk0 = k0 + tk * 2;
  for (int dm = 0; dm < 2; ++dm) {
    const int gm = gm0 + dm;
    if (gm < M) {
      for (int dk = 0; dk < 2; ++dk) {
        const int gk = gk0 + dk;
        if (gk < K) {
          dx[static_cast<long long>(gm) * K + gk] = acc[dm][dk] * global_scale;
        }
      }
    }
  }
}

// BF16 backward dX helper (used by chunked CE when lm_head is BF16)
__global__ void __launch_bounds__(256) bf16_backward_dx_kernel(
    const float* __restrict__ dy, const uint16_t* __restrict__ w_bf16, float* __restrict__ dx,
    int M, int N, int K) {
  __shared__ float s_dy[kBwdBM][kBwdBN + 1];
  __shared__ float s_w[kBwdBN][kBwdBK + 1];

  const int m0 = blockIdx.y * kBwdBM;
  const int k0 = blockIdx.x * kBwdBK;
  const int tid = threadIdx.x;
  const int tm = tid >> 5;
  const int tk = tid & 31;

  float acc[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};
  for (int n0 = 0; n0 < N; n0 += kBwdBN) {
    for (int i = tid; i < kBwdBM * kBwdBN; i += 256) {
      const int lm = i >> 5, ln = i & 31;
      const int gm = m0 + lm, gn = n0 + ln;
      s_dy[lm][ln] = (gm < M && gn < N) ? dy[static_cast<long long>(gm) * N + gn] : 0.0f;
    }
    for (int i = tid; i < kBwdBN * kBwdBK; i += 256) {
      const int ln = i >> 6, lk = i & 63;
      const int gn = n0 + ln, gk = k0 + lk;
      s_w[ln][lk] = (gn < N && gk < K) ? bf2f(__ldg(w_bf16 + static_cast<long long>(gn) * K + gk))
                                       : 0.0f;
    }
    __syncthreads();
    const int lm0 = tm * 2, lk0 = tk * 2;
#pragma unroll 4
    for (int ln = 0; ln < kBwdBN; ++ln) {
      const float d0 = s_dy[lm0 + 0][ln];
      const float d1 = s_dy[lm0 + 1][ln];
      const float w0 = s_w[ln][lk0 + 0];
      const float w1 = s_w[ln][lk0 + 1];
      acc[0][0] = __fmaf_rn(d0, w0, acc[0][0]);
      acc[0][1] = __fmaf_rn(d0, w1, acc[0][1]);
      acc[1][0] = __fmaf_rn(d1, w0, acc[1][0]);
      acc[1][1] = __fmaf_rn(d1, w1, acc[1][1]);
    }
    __syncthreads();
  }
  const int gm0 = m0 + tm * 2, gk0 = k0 + tk * 2;
  for (int dm = 0; dm < 2; ++dm) {
    const int gm = gm0 + dm;
    if (gm < M) {
      for (int dk = 0; dk < 2; ++dk) {
        const int gk = gk0 + dk;
        if (gk < K) dx[static_cast<long long>(gm) * K + gk] = acc[dm][dk];
      }
    }
  }
}

// W8A16 backward dX helper (used by chunked CE when lm_head is W8A16)
__global__ void __launch_bounds__(256) w8a16_backward_dx_kernel(
    const float* __restrict__ dy, const int8_t* __restrict__ w_q,
    const float* __restrict__ row_scale, float* __restrict__ dx, int M, int N, int K) {
  __shared__ float s_dy[kBwdBM][kBwdBN + 1];
  __shared__ float s_w[kBwdBN][kBwdBK + 1];

  const int m0 = blockIdx.y * kBwdBM;
  const int k0 = blockIdx.x * kBwdBK;
  const int tid = threadIdx.x;
  const int tm = tid >> 5;
  const int tk = tid & 31;

  float acc[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};
  for (int n0 = 0; n0 < N; n0 += kBwdBN) {
    for (int i = tid; i < kBwdBM * kBwdBN; i += 256) {
      const int lm = i >> 5, ln = i & 31;
      const int gm = m0 + lm, gn = n0 + ln;
      float v = 0.0f;
      if (gm < M && gn < N) {
        v = dy[static_cast<long long>(gm) * N + gn] * __ldg(row_scale + gn);
      }
      s_dy[lm][ln] = v;
    }
    for (int i = tid; i < kBwdBN * kBwdBK; i += 256) {
      const int ln = i >> 6, lk = i & 63;
      const int gn = n0 + ln, gk = k0 + lk;
      s_w[ln][lk] = (gn < N && gk < K)
                        ? static_cast<float>(__ldg(w_q + static_cast<long long>(gn) * K + gk))
                        : 0.0f;
    }
    __syncthreads();
    const int lm0 = tm * 2, lk0 = tk * 2;
#pragma unroll 4
    for (int ln = 0; ln < kBwdBN; ++ln) {
      const float d0 = s_dy[lm0 + 0][ln];
      const float d1 = s_dy[lm0 + 1][ln];
      const float w0 = s_w[ln][lk0 + 0];
      const float w1 = s_w[ln][lk0 + 1];
      acc[0][0] = __fmaf_rn(d0, w0, acc[0][0]);
      acc[0][1] = __fmaf_rn(d0, w1, acc[0][1]);
      acc[1][0] = __fmaf_rn(d1, w0, acc[1][0]);
      acc[1][1] = __fmaf_rn(d1, w1, acc[1][1]);
    }
    __syncthreads();
  }
  const int gm0 = m0 + tm * 2, gk0 = k0 + tk * 2;
  for (int dm = 0; dm < 2; ++dm) {
    const int gm = gm0 + dm;
    if (gm < M) {
      for (int dk = 0; dk < 2; ++dk) {
        const int gk = gk0 + dk;
        if (gk < K) dx[static_cast<long long>(gm) * K + gk] = acc[dm][dk];
      }
    }
  }
}

// =============================================================================================
// 3. Exact FP32 LoRA Backward: h = x @ A^T, g = dy @ B, dB += s * dy^T @ h, dA += s * g^T @ x
// =============================================================================================
__global__ void __launch_bounds__(256) lora_bwd_hg_kernel(
    const float* __restrict__ x, const float* __restrict__ dy, const float* __restrict__ a,
    const float* __restrict__ b, float* __restrict__ h, float* __restrict__ g, int rows, int K,
    int N, int R) {
  const int row = blockIdx.y;
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r = blockIdx.x * 8 + wid;
  if (row >= rows || r >= R) return;

  const float* xr = x + static_cast<long long>(row) * K;
  const float* ar = a + static_cast<long long>(r) * K;
  float ha = 0.0f;
  for (int k = lane; k < K; k += 32) {
    ha = __fmaf_rn(xr[k], __ldg(ar + k), ha);
  }
  ha = warp_sum(ha);

  const float* dyr = dy + static_cast<long long>(row) * N;
  float ga = 0.0f;
  for (int n = lane; n < N; n += 32) {
    ga = __fmaf_rn(dyr[n], __ldg(b + static_cast<long long>(n) * R + r), ga);
  }
  ga = warp_sum(ga);

  if (lane == 0) {
    h[static_cast<long long>(row) * R + r] = ha;
    g[static_cast<long long>(row) * R + r] = ga;
  }
}

// dB[n, r] += scale * sum_m dy[m, n] * h[m, r]
__global__ void __launch_bounds__(256) lora_bwd_db_kernel(
    const float* __restrict__ dy, const float* __restrict__ h, float* __restrict__ db, float scale,
    int rows, int N, int R) {
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  const int r = blockIdx.y;
  if (n >= N || r >= R) return;
  float acc = 0.0f;
  for (int m = 0; m < rows; ++m) {
    acc = __fmaf_rn(dy[static_cast<long long>(m) * N + n], h[static_cast<long long>(m) * R + r],
                    acc);
  }
  db[static_cast<long long>(n) * R + r] += acc * scale;
}

// dA[r, k] += scale * sum_m g[m, r] * x[m, k]
__global__ void __launch_bounds__(256) lora_bwd_da_kernel(
    const float* __restrict__ g, const float* __restrict__ x, float* __restrict__ da, float scale,
    int rows, int K, int R) {
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  const int r = blockIdx.y;
  if (k >= K || r >= R) return;
  float acc = 0.0f;
  for (int m = 0; m < rows; ++m) {
    acc = __fmaf_rn(g[static_cast<long long>(m) * R + r], x[static_cast<long long>(m) * K + k],
                    acc);
  }
  da[static_cast<long long>(r) * K + k] += acc * scale;
}

// dx_inout[m, k] += scale * sum_r g[m, r] * A[r, k]
__global__ void __launch_bounds__(256) lora_bwd_dx_add_kernel(
    const float* __restrict__ g, const float* __restrict__ a, float* __restrict__ dx_inout,
    float scale, int rows, int K, int R) {
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  const int m = blockIdx.y;
  if (k >= K || m >= rows) return;
  const float* gm = g + static_cast<long long>(m) * R;
  float acc = 0.0f;
  for (int r = 0; r < R; ++r) {
    acc = __fmaf_rn(gm[r], __ldg(a + static_cast<long long>(r) * K + k), acc);
  }
  dx_inout[static_cast<long long>(m) * K + k] += acc * scale;
}

// =============================================================================================
// 4. Chunked Fused Cross-Entropy Loss + dLogits (Online Log-Sum-Exp)
// =============================================================================================
__global__ void __launch_bounds__(256) ce_chunk_softmax_grad_kernel(
    const float* __restrict__ logits_f32, const uint16_t* __restrict__ logits_bf16,
    const int32_t* __restrict__ targets, float* __restrict__ dlogits, float* __restrict__ loss_sum,
    int32_t* __restrict__ valid_count, int rows, int vocab, float grad_scale, int ignore_index) {
  __shared__ float s_buf[8];
  const int r = blockIdx.x;
  if (r >= rows) return;
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;

  const int32_t tgt = targets[r];
  const bool valid = (tgt != ignore_index) && (tgt >= 0) && (tgt < vocab);
  float* dl = dlogits + static_cast<long long>(r) * vocab;
  if (!valid) {
    for (int v = tid; v < vocab; v += blockDim.x) dl[v] = 0.0f;
    return;
  }

  auto load_logit = [&](int v) -> float {
    const long long idx = static_cast<long long>(r) * vocab + v;
    return logits_f32 ? logits_f32[idx] : bf2f(logits_bf16[idx]);
  };

  // Pass 1: row max
  float lmax = -1.0e38f;
  for (int v = tid; v < vocab; v += blockDim.x) {
    lmax = fmaxf(lmax, load_logit(v));
  }
  lmax = warp_max(lmax);
  if (lane == 0) s_buf[wid] = lmax;
  __syncthreads();
  if (tid == 0) {
    float m = s_buf[0];
    for (int w = 1; w < 8; ++w) m = fmaxf(m, s_buf[w]);
    s_buf[0] = m;
  }
  __syncthreads();
  const float row_max = s_buf[0];

  // Pass 2: sum(exp(x - row_max))
  float lsum = 0.0f;
  for (int v = tid; v < vocab; v += blockDim.x) {
    lsum += expf(load_logit(v) - row_max);
  }
  lsum = warp_sum(lsum);
  if (lane == 0) s_buf[wid] = lsum;
  __syncthreads();
  if (tid == 0) {
    float s = 0.0f;
    for (int w = 0; w < 8; ++w) s += s_buf[w];
    s_buf[0] = s;
  }
  __syncthreads();
  const float sum_exp = fmaxf(s_buf[0], 1.0e-30f);
  const float inv_sum = 1.0f / sum_exp;

  // Pass 3: dlogits[v] = (softmax(v) - 1_{v==tgt}) * grad_scale
  for (int v = tid; v < vocab; v += blockDim.x) {
    const float p = expf(load_logit(v) - row_max) * inv_sum;
    dl[v] = (p - (v == tgt ? 1.0f : 0.0f)) * grad_scale;
  }

  if (tid == 0) {
    const float lse = row_max + logf(sum_exp);
    const float nll = lse - load_logit(tgt);
    if (loss_sum) atomicAdd(loss_sum, nll);
    if (valid_count) atomicAdd(valid_count, 1);
  }
}

// =============================================================================================
// 5. Fused FP32 AdamW Optimizer Step (+ Optional Live BF16 Inference Shadow Sync)
// =============================================================================================
__global__ void __launch_bounds__(256) adamw_step_f32_kernel(
    float* __restrict__ param, const float* __restrict__ grad, float* __restrict__ m,
    float* __restrict__ v, uint16_t* __restrict__ shadow_bf16, size_t n, float lr, float beta1,
    float beta2, float eps, float weight_decay, float inv_bc1, float inv_bc2) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float p = param[i];
  const float g = grad[i];
  // Decoupled weight decay
  p -= lr * weight_decay * p;
  const float mi = beta1 * m[i] + (1.0f - beta1) * g;
  const float vi = beta2 * v[i] + (1.0f - beta2) * g * g;
  m[i] = mi;
  v[i] = vi;
  const float m_hat = mi * inv_bc1;
  const float v_hat = vi * inv_bc2;
  p -= lr * m_hat / (sqrtf(v_hat) + eps);
  param[i] = p;
  if (shadow_bf16) shadow_bf16[i] = f2bf(p);
}

}  // namespace

size_t lora_forward_workspace_bytes(int max_rows, int max_rank) {
  if (max_rows <= 0 || max_rank <= 0) return 0;
  return align256(static_cast<size_t>(max_rows) * static_cast<size_t>(max_rank) * sizeof(float));
}

int launch_lora_add_bf16(const uint16_t* x, const LoraAdapterWeight& lora, uint16_t* y_inout,
                         void* workspace, int rows, Stream stream) {
  if (!lora.active()) return 0;
  if (!x || !y_inout || !workspace || rows <= 0) return kInvalid;

  auto* h_f32 = static_cast<float*>(workspace);
  const dim3 g1(blocks_for(lora.rank, 8), static_cast<unsigned>(rows));
  lora_proj_a_bf16_kernel<<<g1, 256, 0, stream>>>(x, lora.a_bf16, h_f32, rows, lora.in_features,
                                                  lora.rank);
  const dim3 g2(blocks_for(lora.out_features, 256), static_cast<unsigned>(rows));
  lora_add_b_bf16_kernel<<<g2, 256, 0, stream>>>(h_f32, lora.b_bf16, y_inout, lora.scale, rows,
                                                 lora.out_features, lora.rank);
  return last_error();
}

int launch_nvfp4_backward_dx_f32(const float* dy, const Weight& w_nvfp4, float* dx, int rows,
                                 int out_features, int in_features, Stream stream) {
  if (!dy || !dx || !w_nvfp4.weight || !w_nvfp4.scale) return kInvalid;
  if (w_nvfp4.format != WeightFormat::NVFP4) return kInvalid;
  if (rows <= 0 || out_features <= 0 || in_features <= 0 || (in_features % 16) != 0)
    return kInvalid;

  const dim3 grid(blocks_for(in_features, kBwdBK), blocks_for(rows, kBwdBM));
  nvfp4_backward_dx_kernel<false><<<grid, 256, 0, stream>>>(
      dy, static_cast<const uint8_t*>(w_nvfp4.weight), w_nvfp4.scale, w_nvfp4.global_scale, dx,
      rows, out_features, in_features);
  return last_error();
}

int launch_nvfp4_backward_dx_bf16(const uint16_t* dy, const Weight& w_nvfp4, float* dx, int rows,
                                  int out_features, int in_features, Stream stream) {
  if (!dy || !dx || !w_nvfp4.weight || !w_nvfp4.scale) return kInvalid;
  if (w_nvfp4.format != WeightFormat::NVFP4) return kInvalid;
  if (rows <= 0 || out_features <= 0 || in_features <= 0 || (in_features % 16) != 0)
    return kInvalid;

  const dim3 grid(blocks_for(in_features, kBwdBK), blocks_for(rows, kBwdBM));
  nvfp4_backward_dx_kernel<true><<<grid, 256, 0, stream>>>(
      dy, static_cast<const uint8_t*>(w_nvfp4.weight), w_nvfp4.scale, w_nvfp4.global_scale, dx,
      rows, out_features, in_features);
  return last_error();
}

size_t lora_backward_workspace_bytes(int max_rows, int max_rank) {
  if (max_rows <= 0 || max_rank <= 0) return 0;
  const size_t one =
      align256(static_cast<size_t>(max_rows) * static_cast<size_t>(max_rank) * sizeof(float));
  return 2u * one;  // h[rows, rank] + g[rows, rank]
}

int launch_lora_backward_f32(const float* x_f32, const float* dy_f32, const float* a_f32,
                             const float* b_f32, float scale, float* dx_inout, float* da_acc,
                             float* db_acc, void* workspace, int rows, int in_features,
                             int out_features, int rank, Stream stream) {
  if (!x_f32 || !dy_f32 || !a_f32 || !b_f32 || !workspace) return kInvalid;
  if (rows <= 0 || in_features <= 0 || out_features <= 0 || rank <= 0) return kInvalid;

  const size_t one =
      align256(static_cast<size_t>(rows) * static_cast<size_t>(rank) * sizeof(float));
  auto* base = static_cast<char*>(workspace);
  auto* h = reinterpret_cast<float*>(base);
  auto* g = reinterpret_cast<float*>(base + one);

  const dim3 ghg(blocks_for(rank, 8), static_cast<unsigned>(rows));
  lora_bwd_hg_kernel<<<ghg, 256, 0, stream>>>(x_f32, dy_f32, a_f32, b_f32, h, g, rows, in_features,
                                              out_features, rank);
  if (db_acc) {
    const dim3 gdb(blocks_for(out_features, 256), static_cast<unsigned>(rank));
    lora_bwd_db_kernel<<<gdb, 256, 0, stream>>>(dy_f32, h, db_acc, scale, rows, out_features, rank);
  }
  if (da_acc) {
    const dim3 gda(blocks_for(in_features, 256), static_cast<unsigned>(rank));
    lora_bwd_da_kernel<<<gda, 256, 0, stream>>>(g, x_f32, da_acc, scale, rows, in_features, rank);
  }
  if (dx_inout) {
    const dim3 gdx(blocks_for(in_features, 256), static_cast<unsigned>(rows));
    lora_bwd_dx_add_kernel<<<gdx, 256, 0, stream>>>(g, a_f32, dx_inout, scale, rows, in_features,
                                                    rank);
  }
  return last_error();
}

size_t chunked_ce_workspace_bytes(int chunk_rows, int vocab, int hidden) {
  if (chunk_rows <= 0 || vocab <= 0 || hidden <= 0) return 0;
  const size_t logits_b =
      align256(static_cast<size_t>(chunk_rows) * static_cast<size_t>(vocab) * sizeof(float));
  const size_t logits_bf =
      align256(static_cast<size_t>(chunk_rows) * static_cast<size_t>(vocab) * sizeof(uint16_t));
  const size_t dlogits_b = logits_b;
  const size_t mxf4_ws = align256(gemm_nvfp4_mxf4_workspace_bytes(chunk_rows, hidden));
  return logits_b + logits_bf + dlogits_b + mxf4_ws;
}

int launch_chunked_ce_loss_grad(const uint16_t* h_bf16, const Weight& lm_head,
                                const int32_t* targets, float* d_loss_sum, int32_t* d_valid_count,
                                float* dh_out, void* workspace, int total_rows, int chunk_rows,
                                int vocab, int hidden, float grad_scale, int ignore_index,
                                Stream stream) {
  if (!h_bf16 || !lm_head.weight || !targets || !dh_out || !workspace) return kInvalid;
  if (total_rows <= 0 || chunk_rows <= 0 || vocab <= 0 || hidden <= 0) return kInvalid;

  if (d_loss_sum) {
    cudaError_t ce = cudaMemsetAsync(d_loss_sum, 0, sizeof(float), stream);
    if (ce != cudaSuccess) return static_cast<int>(ce);
  }
  if (d_valid_count) {
    cudaError_t ce = cudaMemsetAsync(d_valid_count, 0, sizeof(int32_t), stream);
    if (ce != cudaSuccess) return static_cast<int>(ce);
  }

  const size_t logits_b =
      align256(static_cast<size_t>(chunk_rows) * static_cast<size_t>(vocab) * sizeof(float));
  const size_t logits_bf =
      align256(static_cast<size_t>(chunk_rows) * static_cast<size_t>(vocab) * sizeof(uint16_t));
  auto* base = static_cast<char*>(workspace);
  auto* logits_f32 = reinterpret_cast<float*>(base);
  auto* logits_bf16 = reinterpret_cast<uint16_t*>(base + logits_b);
  auto* dlogits = reinterpret_cast<float*>(base + logits_b + logits_bf);
  void* mxf4_ws = base + 2u * logits_b + logits_bf;

  const bool use_mxf4 =
      (lm_head.format == WeightFormat::NVFP4) && ((hidden % 64) == 0) && mxf4_device_is_sm120();

  for (int r0 = 0; r0 < total_rows; r0 += chunk_rows) {
    const int cr = std::min(chunk_rows, total_rows - r0);
    const uint16_t* hc = h_bf16 + static_cast<size_t>(r0) * hidden;
    const int32_t* tc = targets + r0;
    float* dhc = dh_out + static_cast<size_t>(r0) * hidden;

    bool have_f32 = false;
    if (use_mxf4 && cr >= 16) {
      const int rc =
          launch_gemm_nvfp4_mxf4(hc, lm_head, nullptr, logits_f32, mxf4_ws, cr, vocab, hidden, stream);
      if (rc != 0) return rc;
      have_f32 = true;
    } else {
      const int rc = launch_gemv(lm_head, hc, logits_bf16, nullptr, cr, vocab, hidden, stream);
      if (rc != 0) return rc;
    }

    ce_chunk_softmax_grad_kernel<<<static_cast<unsigned>(cr), 256, 0, stream>>>(
        have_f32 ? logits_f32 : nullptr, have_f32 ? nullptr : logits_bf16, tc, dlogits, d_loss_sum,
        d_valid_count, cr, vocab, grad_scale, ignore_index);
    if (int rc = last_error(); rc != 0) return rc;

    if (lm_head.format == WeightFormat::NVFP4) {
      const int rc = launch_nvfp4_backward_dx_f32(dlogits, lm_head, dhc, cr, vocab, hidden, stream);
      if (rc != 0) return rc;
    } else if (lm_head.format == WeightFormat::BF16) {
      const dim3 grid(blocks_for(hidden, kBwdBK), blocks_for(cr, kBwdBM));
      bf16_backward_dx_kernel<<<grid, 256, 0, stream>>>(
          dlogits, static_cast<const uint16_t*>(lm_head.weight), dhc, cr, vocab, hidden);
      if (int rc = last_error(); rc != 0) return rc;
    } else if (lm_head.format == WeightFormat::W8A16 && lm_head.row_scale != nullptr) {
      const dim3 grid(blocks_for(hidden, kBwdBK), blocks_for(cr, kBwdBM));
      w8a16_backward_dx_kernel<<<grid, 256, 0, stream>>>(
          dlogits, static_cast<const int8_t*>(lm_head.weight), lm_head.row_scale, dhc, cr, vocab,
          hidden);
      if (int rc = last_error(); rc != 0) return rc;
    } else {
      return kInvalid;
    }
  }
  return last_error();
}

int launch_adamw_step_f32(float* param, const float* grad, float* exp_avg, float* exp_avg_sq,
                          uint16_t* param_bf16_shadow, size_t n, float lr, float beta1, float beta2,
                          float eps, float weight_decay, int step, Stream stream) {
  if (!param || !grad || !exp_avg || !exp_avg_sq || n == 0 || step <= 0) return kInvalid;
  const float inv_bc1 = 1.0f / (1.0f - std::pow(beta1, static_cast<float>(step)));
  const float inv_bc2 = 1.0f / (1.0f - std::pow(beta2, static_cast<float>(step)));
  const unsigned grid = blocks_for(static_cast<long long>(n), 256);
  adamw_step_f32_kernel<<<grid, 256, 0, stream>>>(param, grad, exp_avg, exp_avg_sq,
                                                  param_bf16_shadow, n, lr, beta1, beta2, eps,
                                                  weight_decay, inv_bc1, inv_bc2);
  return last_error();
}

}  // namespace bf::qwen4
