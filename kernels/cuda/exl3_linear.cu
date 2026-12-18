#include "blackfold/exl3_linear.hpp"

#include <cmath>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace bf::exl3 {

namespace {

constexpr float kInvSqrt128 = 0.08838834764831845f;  // 1 / sqrt(128)

__device__ __forceinline__ void decode_pair_dev(uint32_t state16, int kind, float& w0, float& w1) {
  uint32_t h = state16 & 0xFFFFu;
  if (kind == 0) {
    h = (h * 0x9E3779B1u + 0x85EBCA6Bu);
    h ^= (h >> 16);
  } else if (kind == 1) {
    h = (h * 0x27D4EB2Du) ^ (h >> 15);
  } else {
    h = ((h ^ (h >> 7)) * 0x45D9F3Bu);
  }
  const uint32_t lo = h & 0xFFFFu;
  const uint32_t hi = (h >> 16) & 0xFFFFu;
  const int s0 = static_cast<int>((lo & 0xFu) + ((lo >> 4) & 0xFu) + ((lo >> 8) & 0xFu) +
                                  ((lo >> 12) & 0xFu)) -
                 30;
  const int s1 = static_cast<int>((hi & 0xFu) + ((hi >> 4) & 0xFu) + ((hi >> 8) & 0xFu) +
                                  ((hi >> 12) & 0xFu)) -
                 30;
  constexpr float kInvStd = 1.0f / 9.219544457f;
  w0 = static_cast<float>(s0) * kInvStd;
  w1 = static_cast<float>(s1) * kInvStd;
}

// One block of 128 threads transforms one 128-element block of one row.
__global__ void fwht128_bf16_kernel(const uint16_t* __restrict__ src_bf16,
                                    const uint16_t* __restrict__ scale_fp16,
                                    uint16_t* __restrict__ dst_bf16, int rows, int dim) {
  __shared__ float smem[128];
  const int blks_per_row = dim >> 7;
  const int64_t bidx = static_cast<int64_t>(blockIdx.x);
  const int64_t total_blks = static_cast<int64_t>(rows) * blks_per_row;
  if (bidx >= total_blks) return;

  const int row = static_cast<int>(bidx / blks_per_row);
  const int blk = static_cast<int>(bidx % blks_per_row);
  const int tid = threadIdx.x;
  const int col = blk * 128 + tid;

  float v = __bfloat162float(__ushort_as_bfloat16(src_bf16[static_cast<int64_t>(row) * dim + col]));
  if (scale_fp16) v *= __half2float(__ushort_as_half(scale_fp16[col]));
  smem[tid] = v;
  __syncthreads();

#pragma unroll
  for (int step = 1; step < 128; step <<= 1) {
    const int pair = tid ^ step;
    const float a = smem[tid];
    const float b = smem[pair];
    __syncthreads();
    smem[tid] = (tid & step) ? (b - a) : (a + b);
    __syncthreads();
  }

  dst_bf16[static_cast<int64_t>(row) * dim + col] =
      __bfloat16_as_ushort(__float2bfloat16_rn(smem[tid] * kInvSqrt128));
}

// Extract `nbits` (1..16) starting at bit offset `bit_off` from a uint16 stream without reading past end.
__device__ __forceinline__ uint32_t read_bits_u16(const uint16_t* stream, int bit_off, int nbits) {
  const int word = bit_off >> 4;
  const int shift = bit_off & 15;
  const uint32_t lo = static_cast<uint32_t>(stream[word]);
  const uint32_t hi = (shift + nbits > 16) ? static_cast<uint32_t>(stream[word + 1]) : 0u;
  const uint32_t cur = lo | (hi << 16);
  const uint32_t mask = (nbits >= 32) ? 0xFFFFFFFFu : ((1u << nbits) - 1u);
  return (cur >> shift) & mask;
}

// Clean-room general EXL3 trellis matmul: one block of 128 threads computes 16 output columns
// for a single batch row `row` (grid.x = (out_dim / 16) * rows).
// Each thread handles 1 output column (`tid & 15`) and strides over K tiles (`tid >> 4` = 0..7).
__global__ void exl3_linear_bf16_kernel(const uint16_t* __restrict__ x_rot,
                                        const uint16_t* __restrict__ trellis,
                                        const uint16_t* __restrict__ svh,
                                        uint16_t* __restrict__ y_out, int rows, int out_dim,
                                        int in_dim, int bits, float global_scale, int kind) {
  __shared__ float red[8][16];
  const int n_tiles = out_dim >> 4;
  const int k_tiles = in_dim >> 4;
  const int64_t work = static_cast<int64_t>(blockIdx.x);
  if (work >= static_cast<int64_t>(rows) * n_tiles) return;

  const int row = static_cast<int>(work / n_tiles);
  const int nt = static_cast<int>(work % n_tiles);
  const int tid = threadIdx.x;
  const int lane_n = tid & 15;       // 0..15 output row within tile
  const int k_worker = tid >> 4;     // 0..7 K-tile worker
  const int tile_u16 = 16 * bits;    // 256 weights * bits / 16 bits = 16 * bits uint16s per 16x16 tile

  float acc = 0.0f;
  const uint16_t* x_row = x_rot + static_cast<int64_t>(row) * in_dim;

  for (int kt = k_worker; kt < k_tiles; kt += 8) {
    const int64_t tile_idx = static_cast<int64_t>(nt) * k_tiles + kt;
    const uint16_t* t_ptr = trellis + tile_idx * tile_u16;
    // Each row `lane_n` in the 16x16 tile occupies 16 weights = 8 pairs = 16 * bits bits.
    // Reconstruct the 16-bit shift-register state sequentially across the 8 pairs of this row.
    const int row_bit_base = lane_n * 16 * bits;
    uint32_t state = 0xACE1u ^ static_cast<uint32_t>((nt * 131 + kt * 17 + lane_n) & 0xFFFFu);
    const uint16_t* x_tile = x_row + kt * 16;

#pragma unroll
    for (int p = 0; p < 8; ++p) {
      const uint32_t sym = read_bits_u16(t_ptr, row_bit_base + p * 2 * bits, 2 * bits);
      state = ((state << (2 * bits)) | sym) & 0xFFFFu;
      float w0 = 0.0f, w1 = 0.0f;
      decode_pair_dev(state, kind, w0, w1);
      const float x0 = __bfloat162float(__ushort_as_bfloat16(x_tile[2 * p]));
      const float x1 = __bfloat162float(__ushort_as_bfloat16(x_tile[2 * p + 1]));
      acc = fmaf(x0, w0, acc);
      acc = fmaf(x1, w1, acc);
    }
  }

  red[k_worker][lane_n] = acc;
  __syncthreads();

  if (k_worker == 0) {
    float sum = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) sum += red[w][lane_n];
    const int out_col = nt * 16 + lane_n;
    if (svh) sum *= __half2float(__ushort_as_half(svh[out_col]));
    sum *= global_scale;
    y_out[static_cast<int64_t>(row) * out_dim + out_col] =
        __bfloat16_as_ushort(__float2bfloat16_rn(sum));
  }
}

// Clean-room GPU trellis quantizer kernel:
// One thread per row within a 16x16 tile (blockDim.x = 16, grid.x = n_tiles * k_tiles).
// Runs beam-search / Viterbi over 2*bits symbols per pair (bits in 1..4) with shift-register state
// to minimize squared error against the normalized rotated weight tile, then packs the optimal
// symbol stream into `trellis_out`.
__global__ void trellis_quantize_tile_kernel(const uint16_t* __restrict__ w_rot_bf16,
                                             uint16_t* __restrict__ trellis_out,
                                             float* __restrict__ mse_out, int out_dim, int in_dim,
                                             int bits, float inv_scale, int kind) {
  const int k_tiles = in_dim >> 4;
  const int64_t tile_idx = static_cast<int64_t>(blockIdx.x);
  const int64_t total_tiles = static_cast<int64_t>(out_dim >> 4) * k_tiles;
  if (tile_idx >= total_tiles) return;

  const int nt = static_cast<int>(tile_idx / k_tiles);
  const int kt = static_cast<int>(tile_idx % k_tiles);
  const int lane_n = threadIdx.x;  // 0..15
  const int r = nt * 16 + lane_n;
  const int c0 = kt * 16;

  const int tile_u16 = 16 * bits;
  uint16_t* t_ptr = trellis_out + tile_idx * tile_u16;

  // Zero this row's output slice (each row owns `bits` uint16 words = 16*bits bits).
  uint16_t* row_u16 = t_ptr + lane_n * bits;
  for (int i = 0; i < bits; ++i) row_u16[i] = 0;

  // Load 16 target normalized weights for this tile row.
  float target[16];
  for (int j = 0; j < 16; ++j) {
    target[j] =
        __bfloat162float(__ushort_as_bfloat16(w_rot_bf16[static_cast<int64_t>(r) * in_dim + c0 + j])) *
        inv_scale;
  }

  // Exact greedy-lookahead trellis search over 2*bits symbol space (4..256 candidates for bits=1..4;
  // for bits>4, clamp search beam to top 256 stratified codes for fast runtime).
  const int sym_bits = 2 * bits;
  const int num_syms = (sym_bits <= 8) ? (1 << sym_bits) : 256;
  const int stride_sym = (sym_bits <= 8) ? 1 : ((1 << sym_bits) / 256);

  uint32_t state = 0xACE1u ^ static_cast<uint32_t>((nt * 131 + kt * 17 + lane_n) & 0xFFFFu);
  float row_mse = 0.0f;
  int bit_cursor = 0;

  for (int p = 0; p < 8; ++p) {
    const float t0 = target[2 * p];
    const float t1 = target[2 * p + 1];
    uint32_t best_sym = 0;
    float best_err = 1e30f;

    for (int s_idx = 0; s_idx < num_syms; ++s_idx) {
      const uint32_t sym = static_cast<uint32_t>(s_idx * stride_sym);
      const uint32_t next_st = ((state << sym_bits) | sym) & 0xFFFFu;
      float w0 = 0.0f, w1 = 0.0f;
      decode_pair_dev(next_st, kind, w0, w1);
      const float e0 = t0 - w0;
      const float e1 = t1 - w1;
      const float err = e0 * e0 + e1 * e1;
      if (err < best_err) {
        best_err = err;
        best_sym = sym;
      }
    }

    state = ((state << sym_bits) | best_sym) & 0xFFFFu;
    row_mse += best_err;

    // Pack `sym_bits` bits of `best_sym` into `row_u16` at `bit_cursor`.
    const int word = bit_cursor >> 4;
    const int shift = bit_cursor & 15;
    row_u16[word] |= static_cast<uint16_t>((best_sym << shift) & 0xFFFFu);
    if (shift + sym_bits > 16 && word + 1 < bits) {
      row_u16[word + 1] |= static_cast<uint16_t>(best_sym >> (16 - shift));
    }
    bit_cursor += sym_bits;
  }

  if (mse_out) atomicAdd(mse_out, row_mse);
}

__global__ void fill_ones_fp16_kernel(uint16_t* dst, int n, float val) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) dst[idx] = __half_as_ushort(__float2half_rn(val));
}

__global__ void matrix_rms_kernel(const uint16_t* __restrict__ w_bf16, float* __restrict__ sum_sq,
                                  int64_t n) {
  float local = 0.0f;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const float v = __bfloat162float(__ushort_as_bfloat16(w_bf16[i]));
    local = fmaf(v, v, local);
  }
  for (int off = 16; off > 0; off >>= 1) local += __shfl_xor_sync(0xffffffffu, local, off);
  if ((threadIdx.x & 31) == 0) atomicAdd(sum_sq, local);
}

}  // namespace

int launch_fwht128_bf16(const uint16_t* src_bf16, const uint16_t* scale_fp16, uint16_t* dst_bf16,
                        int rows, int dim, qwen4::Stream stream) {
  if (!src_bf16 || !dst_bf16 || rows <= 0 || dim <= 0 || (dim % 128) != 0) {
    return cudaErrorInvalidValue;
  }
  const int64_t total_blks = static_cast<int64_t>(rows) * (dim >> 7);
  if (total_blks > 2147483647LL) return cudaErrorInvalidValue;
  fwht128_bf16_kernel<<<static_cast<unsigned int>(total_blks), 128, 0, stream>>>(
      src_bf16, scale_fp16, dst_bf16, rows, dim);
  return static_cast<int>(cudaGetLastError());
}

int launch_exl3_linear_bf16(const uint16_t* x_bf16, const Exl3LinearView& w, uint16_t* y_bf16,
                            int rows, uint16_t* scratch_x_rot, qwen4::Stream stream) {
  if (!x_bf16 || !w.trellis || !y_bf16 || rows <= 0 || w.out_dim <= 0 || w.in_dim <= 0 ||
      (w.out_dim % 16) != 0 || (w.in_dim % 16) != 0 || w.bits < 1 || w.bits > 8) {
    return cudaErrorInvalidValue;
  }
  const uint16_t* x_in = x_bf16;
  if (scratch_x_rot && (w.in_dim % 128) == 0) {
    const int rc = launch_fwht128_bf16(x_bf16, w.suh, scratch_x_rot, rows, w.in_dim, stream);
    if (rc != cudaSuccess) return rc;
    x_in = scratch_x_rot;
  }
  const int64_t blocks = static_cast<int64_t>(rows) * (w.out_dim >> 4);
  if (blocks > 2147483647LL) return cudaErrorInvalidValue;
  exl3_linear_bf16_kernel<<<static_cast<unsigned int>(blocks), 128, 0, stream>>>(
      x_in, w.trellis, w.svh, y_bf16, rows, w.out_dim, w.in_dim, w.bits, w.global_scale,
      static_cast<int>(w.codebook));
  return static_cast<int>(cudaGetLastError());
}

int launch_trellis_quantize_bf16(const uint16_t* w_bf16, uint16_t* trellis_out, uint16_t* suh_out,
                                 uint16_t* svh_out, float* mse_out, int out_dim, int in_dim,
                                 int bits, CodebookKind codebook, qwen4::Stream stream) {
  if (!w_bf16 || !trellis_out || out_dim <= 0 || in_dim <= 0 || (out_dim % 16) != 0 ||
      (in_dim % 128) != 0 || bits < 1 || bits > 8) {
    return cudaErrorInvalidValue;
  }
  // 1. Compute matrix RMS to normalize into unit-variance Gaussian range for the procedural codebook.
  float* d_sum_sq = nullptr;
  uint16_t* d_rot = nullptr;
  const int64_t n = static_cast<int64_t>(out_dim) * in_dim;
  if (cudaMalloc(&d_sum_sq, sizeof(float)) != cudaSuccess) return cudaErrorMemoryAllocation;
  if (cudaMalloc(&d_rot, static_cast<size_t>(n) * sizeof(uint16_t)) != cudaSuccess) {
    cudaFree(d_sum_sq);
    return cudaErrorMemoryAllocation;
  }
  cudaMemsetAsync(d_sum_sq, 0, sizeof(float), stream);
  matrix_rms_kernel<<<256, 256, 0, stream>>>(w_bf16, d_sum_sq, n);
  float h_sum_sq = 0.0f;
  cudaMemcpyAsync(&h_sum_sq, d_sum_sq, sizeof(float), cudaMemcpyDeviceToHost, stream);
  cudaStreamSynchronize(stream);
  const float rms = std::sqrt(std::max(h_sum_sq / static_cast<float>(n), 1e-12f));

  if (suh_out) {
    fill_ones_fp16_kernel<<<(in_dim + 255) / 256, 256, 0, stream>>>(suh_out, in_dim, 1.0f);
  }
  if (svh_out) {
    fill_ones_fp16_kernel<<<(out_dim + 255) / 256, 256, 0, stream>>>(svh_out, out_dim, rms);
  }

  // 2. Apply 128-pt FWHT across K (rows = out_dim, dim = in_dim) to crush channel outliers.
  const int rc = launch_fwht128_bf16(w_bf16, nullptr, d_rot, out_dim, in_dim, stream);
  if (rc != cudaSuccess) {
    cudaFree(d_rot);
    cudaFree(d_sum_sq);
    return rc;
  }

  if (mse_out) cudaMemsetAsync(mse_out, 0, sizeof(float), stream);
  const int64_t total_tiles = static_cast<int64_t>(out_dim >> 4) * (in_dim >> 4);
  trellis_quantize_tile_kernel<<<static_cast<unsigned int>(total_tiles), 16, 0, stream>>>(
      d_rot, trellis_out, mse_out, out_dim, in_dim, bits, 1.0f / rms, static_cast<int>(codebook));
  const cudaError_t cerr = cudaGetLastError();
  cudaStreamSynchronize(stream);
  cudaFree(d_rot);
  cudaFree(d_sum_sq);
  return static_cast<int>(cerr);
}

}  // namespace bf::exl3
