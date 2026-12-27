// Qwen4-35B-A3B kernels for Intel Arc Pro B-series (Battlemage Xe2 / `bmg`), OpenCL C 3.0.
//
//   ocloc compile -file qwen4_bmg.cl -device bmg \
//         -options "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt"
//
// Math is ported from kernels/cuda/qwen4_{ops.cuh,layers.cu,gemv.cu}: everything is FP32 with
// explicit BF16 rounding (f2bf / bf2f / rbf), no cl_khr_fp16.  FP contraction is disabled and
// divide / sqrt are correctly rounded (build option above) so the CUDA __f*_rn arithmetic is
// reproduced; the reduction ORDER differs from CUDA (16-lane sub-groups), so results agree to
// FP32 round-off before BF16 rounding, not bit-for-bit.
//
// Every kernel uses 16-wide sub-groups.  Kernels that declare reqd_work_group_size must be
// launched with exactly that local size (see bf::xpu::geom in include/blackfold/xpu_runtime.hpp).
// Weights are row-major [N, K] (PyTorch Linear).  BF16 tensors are `ushort` bit patterns.
//
// Host-visible ABI (argument order) is documented above each kernel.
#pragma OPENCL EXTENSION cl_khr_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#pragma OPENCL FP_CONTRACT OFF

#define SG 16
#define Q4_SG16 __attribute__((intel_reqd_sub_group_size(16)))
#define Q4_WG(n) __attribute__((reqd_work_group_size(n, 1, 1)))
#define BARRIER() barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE)

// ================================================================================================
// BF16 helpers
// ================================================================================================
static inline float bf2f(ushort b) { return as_float(((uint)b) << 16); }

// Round-to-nearest-even; NaNs stay quiet NaNs with sign and top payload.
static inline ushort f2bf(float x) {
  return intel_convert_bfloat16_as_ushort(x);
}
static inline float rbf(float x) { return bf2f(f2bf(x)); }

static inline float8 ld8(__global const ushort* p) { return as_float8(convert_uint8(vload8(0, p)) << 16); }

static inline float fma8(float8 a, float8 b, float acc) {
  acc = fma(a.s0, b.s0, acc);
  acc = fma(a.s1, b.s1, acc);
  acc = fma(a.s2, b.s2, acc);
  acc = fma(a.s3, b.s3, acc);
  acc = fma(a.s4, b.s4, acc);
  acc = fma(a.s5, b.s5, acc);
  acc = fma(a.s6, b.s6, acc);
  acc = fma(a.s7, b.s7, acc);
  return acc;
}

// ================================================================================================
// TensorFold glue math (tf_exp <= 1 ulp, HC sigmoid / SiLU on e^-|x|)
// ================================================================================================
static inline float tf_exp(float x) {
  if (x != x) return x;
  if (x > 104.0f) return INFINITY;
  if (x < -104.0f) return 0.0f;
  const float j = fma(x, 0x1.715476p+0f, 0x1.8p+23f) - 0x1.8p+23f;
  float f = fma(j, -0x1.62e4p-1f, x);
  f = fma(j, -0x1.7f7d1cp-20f, f);
  float p = 0x1.a01a02p-13f;
  p = fma(p, f, 0x1.6c16c2p-10f);
  p = fma(p, f, 0x1.111112p-7f);
  p = fma(p, f, 0x1.555556p-5f);
  p = fma(p, f, 0x1.555556p-3f);
  p = fma(p, f, 0.5f);
  p = fma(p, f, 1.0f);
  p = fma(p, f, 1.0f);
  const int i = (int)j;
  const float a = as_float(i > 0 ? 0x7f000000 : 0x02000000);
  const float b = as_float(i > 0 ? (i << 23) : ((i + 250) << 23));
  return (p * a) * b;
}
static inline float hc_sigmoid(float x) {
  const float e = tf_exp(-fabs(x));
  return x < 0.0f ? e / (1.0f + e) : 1.0f / (1.0f + e);
}
static inline float hc_silu(float x) {
  const float e = tf_exp(-fabs(x));
  return (x < 0.0f ? x * e : x) / (1.0f + e);
}
static inline float bsig(float x) { return rbf(hc_sigmoid(x)); }
static inline float bsilu(float x) { return rbf(hc_silu(x)); }
static inline float rms_scale(float ss, int width, float eps) { return 1.0f / sqrt(ss / (float)width + eps); }

// Work-group reductions with a fixed order: sub-group tree, then a serial sum over sub-groups.
// Every work-item of the group must call.  scratch holds >= get_num_sub_groups() floats.
static inline float wg_sum(float v, __local float* scratch) {
  v = sub_group_reduce_add(v);
  if (get_sub_group_local_id() == 0) scratch[get_sub_group_id()] = v;
  BARRIER();
  float total = 0.0f;
  const uint nsg = get_num_sub_groups();
  for (uint w = 0; w < nsg; ++w) total = total + scratch[w];
  BARRIER();
  return total;
}
static inline float wg_max(float v, __local float* scratch) {
  v = sub_group_reduce_max(v);
  if (get_sub_group_local_id() == 0) scratch[get_sub_group_id()] = v;
  BARRIER();
  float m = -INFINITY;
  const uint nsg = get_num_sub_groups();
  for (uint w = 0; w < nsg; ++w) m = fmax(m, scratch[w]);
  BARRIER();
  return m;
}

// ================================================================================================
// Quantized element decoders
// ================================================================================================
static inline float e4m3_to_f(uint code) {
  const uint em = code & 0x7fu;
  const uint s = (code & 0x80u) << 24;
  const uint u = (em >= 8u) ? ((em + 960u) << 20) : as_uint((float)em * 0x1p-9f);
  return as_float(u | s);
}
static inline float ue8m0_to_f(uint u) {
  return as_float((u == 255u) ? 0u : ((u == 0u) ? 0x00400000u : (u << 23)));
}
static inline float fp4_to_f(uint nib) {
  const uint c3 = nib & 7u;
  const uint mag = (c3 >= 2u) ? ((c3 + 252u) << 22) : (c3 ? 0x3f000000u : 0u);
  return as_float(mag | ((nib & 8u) << 28));
}
static inline uint e4m3_to_bf16(uint code) {
  const uint em = code & 0x7fu;
  const uint s = (code & 0x80u) << 8;
  return (em >= 8u) ? (((em + 960u) << 4) | s) : ((as_uint((float)em * 0x1p-9f) >> 16) | s);
}
static inline uint fp4_to_bf16(uint nib) {
  const uint c3 = nib & 7u;
  const uint mag = (c3 >= 2u) ? ((c3 + 252u) << 6) : (c3 ? 0x3f00u : 0u);
  return mag | ((nib & 8u) << 12);
}
static inline uint fp4_pair_to_bf16(uint byte) {
  return fp4_to_bf16(byte & 15u) | (fp4_to_bf16(byte >> 4) << 16);
}

// 8 FP4 codes (one 32-bit word, low nibble first) against 8 activations.
static inline float fp4w_dot(uint w32, float8 x, float acc) {
  acc = fma(x.s0, fp4_to_f(w32 & 15u), acc);
  acc = fma(x.s1, fp4_to_f((w32 >> 4) & 15u), acc);
  acc = fma(x.s2, fp4_to_f((w32 >> 8) & 15u), acc);
  acc = fma(x.s3, fp4_to_f((w32 >> 12) & 15u), acc);
  acc = fma(x.s4, fp4_to_f((w32 >> 16) & 15u), acc);
  acc = fma(x.s5, fp4_to_f((w32 >> 20) & 15u), acc);
  acc = fma(x.s6, fp4_to_f((w32 >> 24) & 15u), acc);
  acc = fma(x.s7, fp4_to_f((w32 >> 28) & 15u), acc);
  return acc;
}

// One NVFP4 chunk = 32 weights (16 bytes) with two E4M3 16-element block scales; xp -> 32 BF16.
// Each 16-block is summed from zero, then acc = fma(block, scale, acc) (as CUDA consume_chunk).
static inline float nvfp4_chunk_dot(uint4 wv, uint s0, uint s1, __global const ushort* xp, float acc) {
  const float8 x0 = ld8(xp), x1 = ld8(xp + 8), x2 = ld8(xp + 16), x3 = ld8(xp + 24);
  const float p0 = fp4w_dot(wv.y, x1, fp4w_dot(wv.x, x0, 0.0f));
  const float p1 = fp4w_dot(wv.w, x3, fp4w_dot(wv.z, x2, 0.0f));
  acc = fma(p0, e4m3_to_f(s0), acc);
  return fma(p1, e4m3_to_f(s1), acc);
}

#define GEMV_MAXR 8

// ================================================================================================
// Quantized GEMV:  y[rows, n] = x[rows, k] . W[n, k]^T,  rows <= 8,  one sub-group per column.
// Lane `l` owns 16-byte weight chunks l, l+16, ...; FP32 accumulation, sub_group_reduce_add.
// ================================================================================================

// q4_gemv_bf16(x, w, y, rows, n, k)           k % 8 == 0
Q4_SG16 Q4_WG(128) __kernel void q4_gemv_bf16(__global const ushort* x, __global const ushort* w,
                                              __global ushort* y, int rows, int n, int k) {
  const int col = (int)get_group_id(0) * 8 + (int)get_sub_group_id();
  if (col >= n) return;
  const int lane = (int)get_sub_group_local_id();
  __global const ushort* wr = w + (long)col * k;
  float acc[GEMV_MAXR];
#pragma unroll
  for (int r = 0; r < GEMV_MAXR; ++r) acc[r] = 0.0f;
  const int nch = k >> 3;
  for (int c = lane; c < nch; c += SG) {
    const float8 wf = ld8(wr + c * 8);
#pragma unroll
    for (int r = 0; r < GEMV_MAXR; ++r)
      if (r < rows) acc[r] = fma8(ld8(x + (long)r * k + c * 8), wf, acc[r]);
  }
#pragma unroll
  for (int r = 0; r < GEMV_MAXR; ++r) {
    const float s = sub_group_reduce_add(acc[r]);
    if (lane == 0 && r < rows) y[(long)r * n + col] = f2bf(s);
  }
}

// q4_gemv_w8a16(x, w_i8, row_scale, y, rows, n, k)   per-row symmetric INT8, k % 16 == 0
Q4_SG16 Q4_WG(128) __kernel void q4_gemv_w8a16(__global const ushort* x, __global const uchar* w,
                                               __global const float* row_scale, __global ushort* y, int rows,
                                               int n, int k) {
  const int col = (int)get_group_id(0) * 8 + (int)get_sub_group_id();
  if (col >= n) return;
  const int lane = (int)get_sub_group_local_id();
  __global const uint* wr = (__global const uint*)(w + (long)col * k);
  float acc[GEMV_MAXR];
#pragma unroll
  for (int r = 0; r < GEMV_MAXR; ++r) acc[r] = 0.0f;
  const int nch = k >> 4;
  for (int c = lane; c < nch; c += SG) {
    const uint4 wv = vload4(c, wr);
    const float8 wa = convert_float8(as_char8((uint2)(wv.x, wv.y)));
    const float8 wb = convert_float8(as_char8((uint2)(wv.z, wv.w)));
#pragma unroll
    for (int r = 0; r < GEMV_MAXR; ++r) {
      if (r < rows) {
        __global const ushort* xp = x + (long)r * k + c * 16;
        acc[r] = fma8(ld8(xp + 8), wb, fma8(ld8(xp), wa, acc[r]));
      }
    }
  }
  const float rs = row_scale[col];
#pragma unroll
  for (int r = 0; r < GEMV_MAXR; ++r) {
    const float s = sub_group_reduce_add(acc[r]);
    if (lane == 0 && r < rows) y[(long)r * n + col] = f2bf(s * rs);
  }
}

// q4_gemv_mxfp8(x, w_e4m3, scale_ue8m0, y, rows, n, k)   OCP MX, group 32, k % 32 == 0
Q4_SG16 Q4_WG(128) __kernel void q4_gemv_mxfp8(__global const ushort* x, __global const uchar* w,
                                               __global const uchar* scale, __global ushort* y, int rows, int n,
                                               int k) {
  const int col = (int)get_group_id(0) * 8 + (int)get_sub_group_id();
  if (col >= n) return;
  const int lane = (int)get_sub_group_local_id();
  __global const uint* wr = (__global const uint*)(w + (long)col * k);
  __global const uchar* sr = scale + (long)col * (k >> 5);
  float acc[GEMV_MAXR];
#pragma unroll
  for (int r = 0; r < GEMV_MAXR; ++r) acc[r] = 0.0f;
  const int nch = k >> 4;
  for (int c = lane; c < nch; c += SG) {
    const uint4 wv = vload4(c, wr);
    const float sc = ue8m0_to_f(sr[c >> 1]);
    const uint words[4] = {wv.x, wv.y, wv.z, wv.w};
    float8 wa, wb;
    float tmp[16];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
      for (int b = 0; b < 4; ++b) tmp[i * 4 + b] = e4m3_to_f((words[i] >> (8 * b)) & 0xffu) * sc;
    }
    wa = (float8)(tmp[0], tmp[1], tmp[2], tmp[3], tmp[4], tmp[5], tmp[6], tmp[7]);
    wb = (float8)(tmp[8], tmp[9], tmp[10], tmp[11], tmp[12], tmp[13], tmp[14], tmp[15]);
#pragma unroll
    for (int r = 0; r < GEMV_MAXR; ++r) {
      if (r < rows) {
        __global const ushort* xp = x + (long)r * k + c * 16;
        acc[r] = fma8(ld8(xp + 8), wb, fma8(ld8(xp), wa, acc[r]));
      }
    }
  }
#pragma unroll
  for (int r = 0; r < GEMV_MAXR; ++r) {
    const float s = sub_group_reduce_add(acc[r]);
    if (lane == 0 && r < rows) y[(long)r * n + col] = f2bf(s);
  }
}

// q4_gemv_nvfp4(x, w_u8, scale_e4m3, global_scale, y, rows, n, k)   ModelOpt E2M1 + E4M3 g16, k % 32 == 0
Q4_SG16 Q4_WG(128) __kernel void q4_gemv_nvfp4(__global const ushort* x, __global const uchar* w,
                                               __global const uchar* scale, float global_scale,
                                               __global ushort* y, int rows, int n, int k) {
  const int col = (int)get_group_id(0) * 8 + (int)get_sub_group_id();
  if (col >= n) return;
  const int lane = (int)get_sub_group_local_id();
  __global const uint* wr = (__global const uint*)(w + (long)col * (k >> 1));
  __global const uchar* sr = scale + (long)col * (k >> 4);
  float acc[GEMV_MAXR];
#pragma unroll
  for (int r = 0; r < GEMV_MAXR; ++r) acc[r] = 0.0f;
  const int nch = k >> 5;
  for (int c = lane; c < nch; c += SG) {
    const uint4 wv = vload4(c, wr);
    const uint s0 = sr[2 * c], s1 = sr[2 * c + 1];
#pragma unroll
    for (int r = 0; r < GEMV_MAXR; ++r)
      if (r < rows) acc[r] = nvfp4_chunk_dot(wv, s0, s1, x + (long)r * k + c * 32, acc[r]);
  }
#pragma unroll
  for (int r = 0; r < GEMV_MAXR; ++r) {
    const float s = sub_group_reduce_add(acc[r]);
    if (lane == 0 && r < rows) y[(long)r * n + col] = f2bf(s * global_scale);
  }
}

// q4_quantize_w8a16(w_bf16, q_i8, row_scale, n, k)   online BF16 -> W8A16, one sub-group per row
//   row_scale = max|w| / 127 (1 for an all-zero row);  q = clamp(rint(w / row_scale), -127, 127)
Q4_SG16 Q4_WG(128) __kernel void q4_quantize_w8a16(__global const ushort* w, __global char* q,
                                                   __global float* row_scale, int n, int k) {
  const int row = (int)get_group_id(0) * 8 + (int)get_sub_group_id();
  if (row >= n) return;
  const int lane = (int)get_sub_group_local_id();
  __global const ushort* wr = w + (long)row * k;
  float amax = 0.0f;
  for (int i = lane; i < k; i += SG) amax = fmax(amax, fabs(bf2f(wr[i])));
  amax = sub_group_reduce_max(amax);
  const float scale = amax > 0.0f ? amax / 127.0f : 1.0f;
  __global char* qr = q + (long)row * k;
  for (int i = lane; i < k; i += SG) {
    const float v = rint(bf2f(wr[i]) / scale);
    qr[i] = (char)(int)fmin(fmax(v, -127.0f), 127.0f);
  }
  if (lane == 0) row_scale[row] = scale;
}

// FP32 -> OCP E4M3 (fn), round-to-nearest-even, saturating at +-448.
static inline uint f_to_e4m3(float x) {
  if (x != x) return 0x7fu;
  const uint sign = x < 0.0f ? 0x80u : 0u;
  float ax = fabs(x);
  if (ax >= 448.0f) return sign | 0x7eu;
  if (ax < 0x1p-10f) return sign;
  if (ax < 0x1p-6f) {
    // subnormal: m * 2^-9, m in 0..8 (m==8 rounds up to min normal 1.0 * 2^-6 = e=1, m=0)
    const uint m = (uint)rint(ax * 512.0f);
    if (m >= 8u) return sign | (1u << 3);
    return sign | m;
  }
  const uint bits = as_uint(ax);
  int e = (int)((bits >> 23) & 0xffu) - 120;
  const uint mant = bits & 0x7fffffu;
  // round mantissa top 3 bits with round-to-nearest-even
  const uint top = mant >> 20;
  const uint rem = mant & 0xfffffu;
  uint m = top + ((rem > 0x80000u || (rem == 0x80000u && (top & 1u))) ? 1u : 0u);
  if (m >= 8u) { m = 0u; ++e; }
  if (e >= 15 && m >= 7u) return sign | 0x7eu;
  if (e > 15) return sign | 0x7eu;
  return sign | ((uint)e << 3) | m;
}

static inline uint e2m1_mag_code(float y) {
  uint c = 0u;
  c += y > 0.25f ? 1u : 0u;
  c += y >= 0.75f ? 1u : 0u;
  c += y > 1.25f ? 1u : 0u;
  c += y >= 1.75f ? 1u : 0u;
  c += y > 2.5f ? 1u : 0u;
  c += y >= 3.5f ? 1u : 0u;
  c += y > 5.0f ? 1u : 0u;
  return c;
}

static inline void nvfp4_encode16(const float v[16], float gs, uint* w0, uint* w1, uchar* scode) {
  float bm = 0.0f;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const float a = fabs(v[i]);
    if (a == a && a > bm) bm = a;
  }
  const uint code = f_to_e4m3(bm / (6.0f * gs));
  *scode = (uchar)code;
  const float denom = e4m3_to_f(code) * gs;
  uint p0 = 0u, p1 = 0u;
  if (denom > 0.0f && denom == denom) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const uint mag = e2m1_mag_code(fabs(v[i]) / denom);
      const uint nib = mag | ((mag != 0u && v[i] < 0.0f) ? 8u : 0u);
      p0 |= nib << (4 * i);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const uint mag = e2m1_mag_code(fabs(v[8 + i]) / denom);
      const uint nib = mag | ((mag != 0u && v[8 + i] < 0.0f) ? 8u : 0u);
      p1 |= nib << (4 * i);
    }
  }
  *w0 = p0;
  *w1 = p1;
}

// q4_quantize_nvfp4_bf16(w_bf16, q_u8, scale_e4m3, global_scale, nblocks)  1-D over nblocks = n*(k/16)
__kernel void q4_quantize_nvfp4_bf16(__global const ushort* w, __global uchar* q, __global uchar* scale,
                                     float gs, long nblocks) {
  const long b = (long)get_global_id(0);
  if (b >= nblocks) return;
  __global const ushort* src = w + b * 16;
  float v[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) v[i] = bf2f(src[i]);
  uint w0, w1;
  uchar sc;
  nvfp4_encode16(v, gs, &w0, &w1, &sc);
  ((__global uint*)q)[b * 2 + 0] = w0;
  ((__global uint*)q)[b * 2 + 1] = w1;
  scale[b] = sc;
}

// q4_quantize_nvfp4_mxfp8(w_e4m3, s_ue8m0, q_u8, scale_e4m3, global_scale, nblocks)  1-D over nblocks = n*(k/16)
__kernel void q4_quantize_nvfp4_mxfp8(__global const uchar* w, __global const uchar* s, __global uchar* q,
                                      __global uchar* scale, float gs, long nblocks) {
  const long b = (long)get_global_id(0);
  if (b >= nblocks) return;
  const float sx = ue8m0_to_f((uint)s[b >> 1]);
  __global const uchar* src = w + b * 16;
  float v[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) v[i] = e4m3_to_f((uint)src[i]) * sx;
  uint w0, w1;
  uchar sc;
  nvfp4_encode16(v, gs, &w0, &w1, &sc);
  ((__global uint*)q)[b * 2 + 0] = w0;
  ((__global uint*)q)[b * 2 + 1] = w1;
  scale[b] = sc;
}

// ================================================================================================
// Embedding + hyper-connections (4-stream residual)
// ================================================================================================
// q4_embed_lookup(tokens, table, out, rows, hidden, streams, vocab)   global = (hidden, rows)
//   out[r, s, :] = table[token[r], :] for every stream s; out-of-range ids give zeros.
__kernel void q4_embed_lookup(__global const int* tokens, __global const ushort* table, __global ushort* out,
                              int rows, int hidden, int streams, int vocab) {
  const int d = (int)get_global_id(0), r = (int)get_global_id(1);
  if (d >= hidden || r >= rows) return;
  const int tok = tokens[r];
  const ushort v = (tok >= 0 && tok < vocab) ? table[(long)tok * hidden + d] : (ushort)0;
  for (int s = 0; s < streams; ++s) out[((long)r * streams + s) * hidden + d] = v;
}

// q4_hc_norm_streams(x, w, y, hidden, streams, eps)   groups = rows * streams, local 256
//   Gemma RMSNorm per stream: y = bf16(x * rinv * (1 + w[s*hidden + d])).
Q4_SG16 Q4_WG(256) __kernel void q4_hc_norm_streams(__global const ushort* x, __global const ushort* w,
                                                    __global ushort* y, int hidden, int streams, float eps) {
  __local float scratch[16];
  const int g = (int)get_group_id(0);
  const int s = g % streams;
  const long base = (long)g * hidden, wbase = (long)s * hidden;
  const int t = (int)get_local_id(0);
  float ss = 0.0f;
  for (int d = t; d < hidden; d += 256) {
    const float v = bf2f(x[base + d]);
    ss = fma(v, v, ss);
  }
  ss = wg_sum(ss, scratch);
  const float rinv = rms_scale(ss, hidden, eps);
  for (int d = t; d < hidden; d += 256) {
    const float n = bf2f(x[base + d]) * rinv;
    y[base + d] = f2bf(n * (1.0f + bf2f(w[wbase + d])));
  }
}

// q4_hc_act(x, y, count, streams, injection)   1-D over count
//   d = bf16(x / streams);  injection ? bf16(2 * bf16(sigmoid(d))) : bf16(silu(d)).
__kernel void q4_hc_act(__global const ushort* x, __global ushort* y, long count, int streams, int injection) {
  const long i = (long)get_global_id(0);
  if (i >= count) return;
  const float d = rbf(bf2f(x[i]) / (float)streams);
  y[i] = f2bf(injection ? 2.0f * rbf(hc_sigmoid(d)) : hc_silu(d));
}

// q4_hc_mix_gated(normed, up, out, rows, hidden, streams)   global = (hidden, rows)
//   out[r, d] = bf16( (sum_s bf16(bf16(sigmoid(up)) * normed)) / streams ).
__kernel void q4_hc_mix_gated(__global const ushort* normed, __global const ushort* up, __global ushort* out,
                              int rows, int hidden, int streams) {
  const int d = (int)get_global_id(0), r = (int)get_global_id(1);
  if (d >= hidden || r >= rows) return;
  const long row = (long)r * streams * hidden;
  float total = 0.0f;
  for (int s = 0; s < streams; ++s) {
    const long at = row + (long)s * hidden + d;
    total = total + rbf(rbf(hc_sigmoid(bf2f(up[at]))) * bf2f(normed[at]));
  }
  out[(long)r * hidden + d] = f2bf(rbf(total / (float)streams));
}

// q4_hc_writeback(h, branch, inject, h_out, count, hidden, streams, round_mid)   1-D over count
//   h_out = round_mid ? bf16(h + bf16(branch*inject)) : bf16(fma(branch, inject, h));  h_out may alias h.
__kernel void q4_hc_writeback(__global const ushort* h, __global const ushort* branch,
                              __global const ushort* inject, __global ushort* h_out, long count, int hidden,
                              int streams, int round_mid) {
  const long i = (long)get_global_id(0);
  if (i >= count) return;
  const long row = i / ((long)hidden * streams);
  const long d = i % hidden, s = (i / hidden) % streams;
  const float x = bf2f(branch[row * hidden + d]), g = bf2f(inject[row * streams + s]), res = bf2f(h[i]);
  h_out[i] = f2bf(round_mid ? res + rbf(x * g) : fma(x, g, res));
}

// ================================================================================================
// Gated DeltaNet (linear attention), one value head per work-group (512 items = 32 sub-groups)
// ================================================================================================
#define DK 128
#define DV 128
#define TAPS 4

static inline float gdn_sigmoid(float x) {
  const float e = exp(-fabs(x));
  return (x < 0.0f ? e : 1.0f) / (1.0f + e);
}
static inline float gdn_silu(float x) {
  const float e = exp(-fabs(x));
  return (x < 0.0f ? x * e : x) / (1.0f + e);
}
static inline float gdn_softplus(float x) { return x > 20.0f ? x : log1p(exp(x)); }

// q4_gdn_step(qkv, z, b, a, conv_tail, conv_w, a_log, dt_bias, norm_w, eps, rows, out, state,
//             NK, NV, gate_sigmoid, flags)                      groups = NV, local 512
//   qkv [rows, C] (C = 2*NK*128 + NV*128), z [rows, NV*128], b/a [rows, NV], conv_tail [3, C] BF16
//   (read only here; advance it with q4_gdn_conv_tail afterwards), conv_w [C, 4] (flags&1: FP32 else
//   BF16), a_log/dt_bias [NV] FP32, norm_w [128] (flags&2: FP32 else BF16), state [NV,128(v),128(k)]
//   FP32 updated in place, out [rows, NV*128] BF16 (may alias z).  flags&4: skip the BF16 rounding of
//   normed*weight; flags&8: round the conv sum to BF16.
//   Per row: 4-tap conv1d + SiLU, L2-norm(q) / L2-norm(k), delta-rule update, RMSNorm, sigmoid gate.
Q4_SG16 Q4_WG(512) __kernel void q4_gdn_step(
    __global const ushort* qkv, __global const ushort* zp, __global const ushort* bp, __global const ushort* ap,
    __global const ushort* cs, __global const void* cw, __global const float* a_log, __global const float* dt_bias,
    __global const void* norm_w, float eps, int rows, __global ushort* out, __global float* state, int NK, int NV,
    int gate_sigmoid, int flags) {
  __local float qs[DK], ks[DK], vs[DV], ys[DV];
  __local float gates[2], rinv_s;
  const int C = 2 * NK * DK + NV * DV;
  const int hv = (int)get_group_id(0), hk = hv / (NV / NK);
  const int t = (int)get_local_id(0), sg = (int)get_sub_group_id(), lane = (int)get_sub_group_local_id();
  int c = -1;
  if (t < DK) c = hk * DK + t;
  else if (t < 2 * DK) c = NK * DK + hk * DK + (t - DK);
  else if (t < 2 * DK + DV) c = 2 * NK * DK + hv * DV + (t - 2 * DK);
  const long sbase = (long)hv * DV * DK;
  float s[4][8];
#pragma unroll
  for (int j = 0; j < 4; ++j)
#pragma unroll
    for (int i = 0; i < 8; ++i) s[j][i] = state[sbase + (long)(sg * 4 + j) * DK + lane * 8 + i];

  for (int r = 0; r < rows; ++r) {
    if (c >= 0) {
      float acc = 0.0f;
#pragma unroll
      for (int tap = 0; tap < TAPS; ++tap) {
        const int at = r + tap;
        const float xv = at < TAPS - 1 ? bf2f(cs[(long)at * C + c]) : bf2f(qkv[(long)(at - (TAPS - 1)) * C + c]);
        const float wv = (flags & 1) ? ((__global const float*)cw)[c * TAPS + tap]
                                     : bf2f(((__global const ushort*)cw)[c * TAPS + tap]);
        acc = acc + wv * xv;
      }
      const float conv = (flags & 8) ? rbf(acc) : acc;
      const float act = rbf(gdn_silu(conv));
      if (t < DK) qs[t] = act;
      else if (t < 2 * DK) ks[t - DK] = act;
      else vs[t - 2 * DK] = act;
    }
    BARRIER();
    if (sg < 2) {  // L2-normalise q (sg 0, also scaled by 1/sqrt(DK)) and k (sg 1)
      __local float* xv = sg == 0 ? qs : ks;
      float v8[8], ss = 0.0f;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        v8[i] = xv[lane * 8 + i];
        ss = ss + v8[i] * v8[i];
      }
      ss = sub_group_reduce_add(ss);
      float inv = 1.0f / sqrt(ss + 1e-6f);
      if (sg == 0) inv = inv * (1.0f / sqrt((float)DK));
#pragma unroll
      for (int i = 0; i < 8; ++i) xv[lane * 8 + i] = v8[i] * inv;
    } else if (sg == 2 && lane == 0) {
      const float bv = bf2f(bp[(long)r * NV + hv]);
      const float av = bf2f(ap[(long)r * NV + hv]);
      gates[0] = exp(-(exp(a_log[hv]) * gdn_softplus(av + dt_bias[hv])));
      gates[1] = rbf(gdn_sigmoid(bv));
    }
    BARRIER();
    const float g = gates[0], beta = gates[1];
    float kk[8], qq[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      kk[i] = ks[lane * 8 + i];
      qq[i] = qs[lane * 8 + i];
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {  // delta rule: S = g*S;  S += k (x) ((v - S k) * beta)
      float kv = 0.0f;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        s[j][i] = s[j][i] * g;
        kv = kv + s[j][i] * kk[i];
      }
      kv = sub_group_reduce_add(kv);
      const float delta = (vs[sg * 4 + j] - kv) * beta;
#pragma unroll
      for (int i = 0; i < 8; ++i) s[j][i] = s[j][i] + kk[i] * delta;
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float o = 0.0f;
#pragma unroll
      for (int i = 0; i < 8; ++i) o = o + s[j][i] * qq[i];
      o = sub_group_reduce_add(o);
      if (lane == 0) ys[sg * 4 + j] = rbf(o);
    }
    BARRIER();
    if (sg == 0) {
      float ss = 0.0f;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float yv = ys[lane * 8 + i];
        ss = ss + yv * yv;
      }
      ss = sub_group_reduce_add(ss);
      if (lane == 0) rinv_s = 1.0f / sqrt(ss / (float)DV + eps);
    }
    BARRIER();
    if (t < DV) {
      const float nw = (flags & 2) ? ((__global const float*)norm_w)[t] : bf2f(((__global const ushort*)norm_w)[t]);
      const float weighted = rbf(ys[t] * rinv_s) * nw;
      const float yn = (flags & 4) ? weighted : rbf(weighted);
      const float zv = bf2f(zp[(long)r * NV * DV + hv * DV + t]);
      const float o = rbf(yn * (gate_sigmoid ? gdn_sigmoid(zv) : gdn_silu(zv)));
      out[(long)r * NV * DV + hv * DV + t] = f2bf(o);
    }
    BARRIER();  // ks / vs / gates / ys are rewritten by the next row
  }
#pragma unroll
  for (int j = 0; j < 4; ++j)
#pragma unroll
    for (int i = 0; i < 8; ++i) state[sbase + (long)(sg * 4 + j) * DK + lane * 8 + i] = s[j][i];
}

// q4_gdn_conv_tail(qkv, tail, rows, C)   1-D over C: tail <- last 3 inputs of (tail ++ qkv[0..rows))
__kernel void q4_gdn_conv_tail(__global const ushort* qkv, __global ushort* tail, int rows, int C) {
  const int c = (int)get_global_id(0);
  if (c >= C) return;
  ushort old[TAPS - 1], nv[TAPS - 1];
#pragma unroll
  for (int i = 0; i < TAPS - 1; ++i) old[i] = tail[(long)i * C + c];
#pragma unroll
  for (int i = 0; i < TAPS - 1; ++i) {
    const int src = rows + i;
    nv[i] = src < TAPS - 1 ? old[src] : qkv[(long)(src - (TAPS - 1)) * C + c];
  }
#pragma unroll
  for (int i = 0; i < TAPS - 1; ++i) tail[(long)i * C + c] = nv[i];
}

// ================================================================================================
// QSA (indexed sparse attention).  One QSA step = q4_qsa_prep -> [q4_qsa_score -> q4_qsa_select]
// (only when pos + 1 > budget) -> q4_qsa_step.  Tensors as in qwen4_kernels.hpp / launch_qsa_step.
// ================================================================================================
#define QSA_MAX_HD 512
#define QSA_MAX_ID 256

static inline float qsa_norm_apply(float x, float rinv, __global const ushort* w, int d, int centered) {
  const float n = x * rinv;
  if (!w) return rbf(n);
  if (centered) return rbf(n * (1.0f + bf2f(w[d])));
  return rbf(rbf(n) * bf2f(w[d]));
}

// q4_qsa_prep(q_gate, k_new, v_new, index_qk, q_norm_w, k_norm_w, iq_norm_w, ik_norm_w, k_cache, v_cache,
//             ik_cache, qn, iq, pos0, max_ctx, H, KV, D, rot, IH, ID, theta, eps, centered)
//   groups = (H + 2*KV + IH + 1, rows), local 256.  Gemma q/k RMSNorm, partial RoPE (first `rot` dims,
//   rotate-half pairing, theta^(2i/rot)), K/V/indexer-K appended to the caches at pos0 + r.
Q4_SG16 Q4_WG(256) __kernel void q4_qsa_prep(
    __global const ushort* q_gate, __global const ushort* k_new, __global const ushort* v_new,
    __global const ushort* index_qk, __global const ushort* q_norm_w, __global const ushort* k_norm_w,
    __global const ushort* iq_norm_w, __global const ushort* ik_norm_w, __global ushort* k_cache,
    __global ushort* v_cache, __global ushort* ik_cache, __global ushort* qn, __global ushort* iq, int pos0,
    int max_ctx, int H, int KV, int D, int rot, int IH, int ID, float theta, float eps, int centered) {
  __local float sm[QSA_MAX_HD];
  __local float scratch[16];
  const int slot = (int)get_group_id(0), r = (int)get_group_id(1), t = (int)get_local_id(0);
  const int pos = pos0 + r;
  if (pos < 0 || pos >= max_ctx) return;
  __global const ushort* src;
  __global const ushort* nw = 0;
  __global ushort* dst;
  int width = D;
  int norm = 1, rope = 0;
  if (slot < H) {
    src = q_gate + ((long)r * H + slot) * 2 * D;
    nw = q_norm_w;
    dst = qn + ((long)r * H + slot) * D;
    rope = 1;
  } else if (slot < H + KV) {
    const int kvh = slot - H;
    src = k_new + ((long)r * KV + kvh) * D;
    nw = k_norm_w;
    dst = k_cache + ((long)kvh * max_ctx + pos) * D;
    rope = 1;
  } else if (slot < H + 2 * KV) {
    const int kvh = slot - H - KV;
    src = v_new + ((long)r * KV + kvh) * D;
    dst = v_cache + ((long)kvh * max_ctx + pos) * D;
    norm = 0;
  } else if (slot < H + 2 * KV + IH) {
    const int ih = slot - H - 2 * KV;
    src = index_qk + ((long)r * (IH + 1) + ih) * ID;
    nw = iq_norm_w;
    dst = iq + ((long)r * IH + ih) * ID;
    width = ID;
  } else {
    src = index_qk + ((long)r * (IH + 1) + IH) * ID;
    nw = ik_norm_w;
    dst = ik_cache + (long)pos * ID;
    width = ID;
  }
  if (!norm) {
    for (int d = t; d < width; d += 256) dst[d] = src[d];
    return;
  }
  float ss = 0.0f;
  for (int d = t; d < width; d += 256) {
    const float v = bf2f(src[d]);
    ss = fma(v, v, ss);
  }
  ss = wg_sum(ss, scratch);
  const float rinv = rms_scale(ss, width, eps);
  for (int d = t; d < width; d += 256) sm[d] = qsa_norm_apply(bf2f(src[d]), rinv, nw, d, centered);
  BARRIER();
  const int half_rot = rot / 2;
  for (int d = t; d < width; d += 256) {
    float yv = sm[d];
    if (rope && d < rot) {
      const int i = d < half_rot ? d : d - half_rot;
      const float inv_freq = 1.0f / pow(theta, (float)(2 * i) / (float)rot);
      const float ang = (float)pos * inv_freq;
      const float cv = rbf(cos(ang)), sv = rbf(sin(ang));
      const float partner = d < half_rot ? -sm[d + half_rot] : sm[d - half_rot];
      yv = rbf(rbf(yv * cv) + rbf(partner * sv));
    }
    dst[d] = f2bf(yv);
  }
}

// q4_qsa_score(iq, ik_cache, scores, max_blocks, pos0, max_ctx, budget, C, IH, ID)
//   groups = (ceil(max_blocks / 8), rows), local 128: one sub-group per indexer block of C tokens.
//   score(b) = sum_h relu(iq_h . mean(ik over block b)).  No-op for dense rows (pos + 1 <= budget).
Q4_SG16 Q4_WG(128) __kernel void q4_qsa_score(__global const ushort* iq, __global const ushort* ikc,
                                              __global float* scores, int max_blocks, int pos0, int max_ctx,
                                              int budget, int C, int IH, int ID) {
  const int r = (int)get_group_id(1), sg = (int)get_sub_group_id(), lane = (int)get_sub_group_local_id();
  const int pos = pos0 + r;
  if (pos < 0 || pos >= max_ctx || budget <= 0 || pos + 1 <= budget) return;
  const int nb = pos / C + 1;
  const int b = (int)get_group_id(0) * 8 + sg;
  if (b >= nb) return;
  const int t0 = b * C, t1 = min(b * C + C - 1, pos);
  const float cnt = (float)(t1 - t0 + 1);
  float kc[QSA_MAX_ID / SG];
#pragma unroll
  for (int i = 0; i < QSA_MAX_ID / SG; ++i) {
    const int d = lane + SG * i;
    float sum = 0.0f;
    if (d < ID)
      for (int tok = t0; tok <= t1; ++tok) sum = sum + bf2f(ikc[(long)tok * ID + d]);
    kc[i] = sum / cnt;
  }
  float score = 0.0f;
  for (int h = 0; h < IH; ++h) {
    __global const ushort* q = iq + ((long)r * IH + h) * ID;
    float dot = 0.0f;
#pragma unroll
    for (int i = 0; i < QSA_MAX_ID / SG; ++i) {
      const int d = lane + SG * i;
      if (d < ID) dot = fma(bf2f(q[d]), kc[i], dot);
    }
    dot = sub_group_reduce_add(dot);
    score = score + fmax(dot, 0.0f);
  }
  if (lane == 0) scores[(long)r * max_blocks + b] = score;
}

// Larger score -> larger key; NaN -> 0 (lowest); +0 == -0.
static inline uint order_key(float f) {
  uint u = as_uint(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return 0u;
  if ((u & 0x7fffffffu) == 0u) u = 0u;
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// Exclusive scan across the work-group (local size 256 = 16 sub-groups); wsum holds >= 16 ints.
static inline int wg_excl_scan(int v, __local int* wsum, int* total) {
  const int lane = (int)get_sub_group_local_id(), w = (int)get_sub_group_id(), nw = (int)get_num_sub_groups();
  const int inc = sub_group_scan_inclusive_add(v);
  if (lane == SG - 1) wsum[w] = inc;
  BARRIER();
  int prefix = 0, tot = 0;
  for (int i = 0; i < nw; ++i) {
    if (i < w) prefix += wsum[i];
    tot += wsum[i];
  }
  BARRIER();
  *total = tot;
  return prefix + inc - v;
}

// q4_qsa_select(scores, sel, cnt, max_blocks, pos0, max_ctx, budget, C)   groups = rows, local 256
//   Exact top-(budget/C) block selection by 4-pass radix select (ties -> lower block, the block holding
//   pos always kept); sel[r, :] = attended token ids ascending-by-block, cnt[r] = attended count.
//   Dense rows only write cnt = pos + 1.
Q4_SG16 Q4_WG(256) __kernel void q4_qsa_select(__global const float* scores, __global int* sel, __global int* cnt,
                                               int max_blocks, int pos0, int max_ctx, int budget, int C) {
  __local uint hist[256];
  __local int wsum[16];
  __local uint s_prefix, s_mask;
  __local int s_need;
  const int r = (int)get_group_id(0), tid = (int)get_local_id(0);
  const int pos = pos0 + r;
  if (pos < 0 || pos >= max_ctx) {
    if (tid == 0) cnt[r] = 0;
    return;
  }
  if (budget <= 0 || pos + 1 <= budget) {
    if (tid == 0) cnt[r] = pos + 1;
    return;
  }
  const int nb = pos / C + 1, K = budget / C;
  __global const float* sc = scores + (long)r * max_blocks;
  if (tid == 0) {
    s_prefix = 0u;
    s_mask = 0u;
    s_need = K;
  }
  BARRIER();
  for (int pass = 0; pass < 4; ++pass) {
    const int shift = 24 - 8 * pass;
    hist[tid] = 0u;
    BARRIER();
    const uint prefix = s_prefix, mask = s_mask;
    for (int b = tid; b < nb; b += 256) {
      const uint k = b == nb - 1 ? 0xffffffffu : order_key(sc[b]);
      if ((k & mask) == prefix) atomic_add((volatile __local uint*)&hist[(k >> shift) & 255u], 1u);
    }
    BARRIER();
    if (tid == 0) {
      uint cum = 0u;
      const uint need = (uint)s_need;
      for (int bin = 255; bin >= 0; --bin) {
        const uint hcount = hist[bin];
        if (cum + hcount >= need) {
          s_need = (int)(need - cum);
          s_prefix = prefix | ((uint)bin << shift);
          s_mask = mask | (255u << shift);
          break;
        }
        cum += hcount;
      }
    }
    BARRIER();
  }
  const uint T = s_prefix;
  const int take_eq = s_need;
  __global int* outp = sel + (long)r * budget;
  int carry_eq = 0, carry_sel = 0;
  for (int base = 0; base < nb; base += 256) {
    const int b = base + tid;
    const uint k = b < nb ? (b == nb - 1 ? 0xffffffffu : order_key(sc[b])) : 0u;
    const int eq = (b < nb && k == T) ? 1 : 0;
    int tot_eq = 0, tot_sel = 0;
    const int eq_rank = carry_eq + wg_excl_scan(eq, wsum, &tot_eq);
    const int s = (b < nb && (k > T || (eq && eq_rank < take_eq))) ? 1 : 0;
    const int idx = carry_sel + wg_excl_scan(s, wsum, &tot_sel);
    if (s) {
      for (int i = 0; i < C; ++i) {
        const int tok = b * C + i;
        outp[idx * C + i] = tok <= pos ? tok : -1;
      }
    }
    carry_eq += tot_eq;
    carry_sel += tot_sel;
  }
  if (tid == 0) cnt[r] = (K - 1) * C + pos % C + 1;
}

// q4_qsa_step(qn, q_gate, k_cache, v_cache, sel, cnt, probs, out, pos0, max_ctx, budget, max_attend, H, KV, D)
//   groups = (H, rows), local 256.  Exact softmax attention in FP32 (scale 1/sqrt(D)) over [0, pos]
//   (dense) or the selected tokens (sparse), GQA, then out = bf16(bf16(attn) * bf16(sigmoid(gate))).
//   probs: [rows, H, max_attend] FP32 scratch.
Q4_SG16 Q4_WG(256) __kernel void q4_qsa_step(
    __global const ushort* qn, __global const ushort* q_gate, __global const ushort* kc, __global const ushort* vc,
    __global const int* sel, __global const int* cnt, __global float* probs, __global ushort* out, int pos0,
    int max_ctx, int budget, int max_attend, int H, int KV, int D) {
  __local float qs[QSA_MAX_HD];
  __local float scratch[16];
  const int h = (int)get_group_id(0), r = (int)get_group_id(1), t = (int)get_local_id(0);
  const int warp = (int)get_sub_group_id(), lane = (int)get_sub_group_local_id();
  const int warps = (int)get_num_sub_groups();
  const int pos = pos0 + r;
  if (pos < 0 || pos >= max_ctx) {
    for (int d = t; d < D; d += 256) out[((long)r * H + h) * D + d] = 0;
    return;
  }
  const int dense = budget <= 0 || pos + 1 <= budget;
  const int n = dense ? pos + 1 : cnt[r];
  __global const int* tl = sel + (long)r * (budget > 0 ? budget : 1);
  for (int d = t; d < D; d += 256) qs[d] = bf2f(qn[((long)r * H + h) * D + d]);
  BARRIER();
  const int kvh = h / (H / KV);
  __global const ushort* kb = kc + (long)kvh * max_ctx * D;
  __global const ushort* vb = vc + (long)kvh * max_ctx * D;
  __global float* pr = probs + ((long)r * H + h) * max_attend;
  const float scale = 1.0f / sqrt((float)D);
  float lmax = -INFINITY;
  for (int j = warp; j < n; j += warps) {
    const int tok = dense ? j : tl[j];
    __global const ushort* krow = kb + (long)tok * D;
    float dot = 0.0f;
    for (int d = lane * 8; d < D; d += SG * 8) dot = fma8(vload8(0, qs + d), ld8(krow + d), dot);
    dot = sub_group_reduce_add(dot);
    const float sv = dot * scale;
    if (lane == 0) pr[j] = sv;
    lmax = fmax(lmax, sv);
  }
  const float m = wg_max(lmax, scratch);
  float sum = 0.0f;
  for (int j = t; j < n; j += 256) {
    const float e = exp(pr[j] - m);
    pr[j] = e;
    sum = sum + e;
  }
  const float total = wg_sum(sum, scratch);
  const long grow = (long)r * H * 2 * D + (long)h * 2 * D + D;
  for (int d = t; d < D; d += 256) {
    float acc = 0.0f;
    for (int j = 0; j < n; ++j) {
      const int tok = dense ? j : tl[j];
      acc = fma(pr[j], bf2f(vb[(long)tok * D + d]), acc);
    }
    const float o = rbf(acc / total);
    const float sgate = rbf(hc_sigmoid(bf2f(q_gate[grow + d])));
    out[((long)r * H + h) * D + d] = f2bf(o * sgate);
  }
}

// ================================================================================================
// Per-layer n-gram embedding (PLE, layer 1) -- shards may live in pinned HOST USM
// ================================================================================================
// q4_ple_gather(ngram, shard_weight, shard_scale, shard_gs, multipliers, offsets, vocab_sizes, head_order,
//               emb, heads, head_dim, max_n, n_shards, rows_per_shard)   groups = (heads, rows), local 128
//   mix = XOR_{i<n} (ulong)ngram[r, i] * (ulong)multipliers[i];  index = offsets[h] + python_mod(mix, vocab[h])
//   emb[r, h*head_dim + d] = bf16((fp4 * e4m3(scale)) * shard_global_scale).  Only head_dim/2 + head_dim/16
//   bytes per head are read per token, directly over PCIe when the shard pointers are host USM.
Q4_SG16 Q4_WG(128) __kernel void q4_ple_gather(
    __global const int* ngram, __global const uchar* __global const* shard_weight,
    __global const uchar* __global const* shard_scale, __global const float* shard_gs,
    __global const long* multipliers, __global const long* offsets, __global const long* vocab_sizes,
    __global const int* head_order, __global ushort* emb, int heads, int head_dim, int max_n, int n_shards,
    long rows_per_shard) {
  __local long s_index;
  const int h = (int)get_group_id(0), r = (int)get_group_id(1), t = (int)get_local_id(0);
  if (t == 0) {
    int n = head_order[h];
    n = n < 1 ? 1 : (n > max_n ? max_n : n);
    ulong mix = 0ul;
    for (int i = 0; i < n; ++i) mix ^= (ulong)((long)ngram[(long)r * max_n + i]) * (ulong)multipliers[i];
    const long v = vocab_sizes[h];
    long rem = (long)mix % v;
    if (rem < 0) rem += v;
    s_index = offsets[h] + rem;
  }
  BARRIER();
  const long index = s_index;
  const long shard = index / rows_per_shard, row = index - shard * rows_per_shard;
  __global ushort* dst = emb + ((long)r * heads + h) * head_dim;
  const int ok = index >= 0 && shard < n_shards;
  __global const uchar* w = ok ? shard_weight[shard] + row * (head_dim / 2) : 0;
  __global const uchar* s = ok ? shard_scale[shard] + row * (head_dim / 16) : 0;
  const float gs = ok ? shard_gs[shard] : 0.0f;
  for (int d = t; d < head_dim; d += 128) {
    if (!ok) {
      dst[d] = 0;
      continue;
    }
    const uint code = ((uint)w[d >> 1] >> ((d & 1) * 4)) & 15u;
    dst[d] = f2bf((fp4_to_f(code) * e4m3_to_f((uint)s[d >> 4])) * gs);
  }
}

// q4_ple_gather_fp8(ngram, shard_weight, shard_gs, multipliers, offsets, vocab_sizes, head_order,
//                   emb, heads, head_dim, max_n, n_shards, rows_per_shard)   groups = (heads, rows), local 128
Q4_SG16 Q4_WG(128) __kernel void q4_ple_gather_fp8(
    __global const int* ngram, __global const uchar* __global const* shard_weight,
    __global const float* shard_gs, __global const long* multipliers, __global const long* offsets,
    __global const long* vocab_sizes, __global const int* head_order, __global ushort* emb, int heads,
    int head_dim, int max_n, int n_shards, long rows_per_shard) {
  __local long s_index;
  const int h = (int)get_group_id(0), r = (int)get_group_id(1), t = (int)get_local_id(0);
  if (t == 0) {
    int n = head_order[h];
    n = n < 1 ? 1 : (n > max_n ? max_n : n);
    ulong mix = 0ul;
    for (int i = 0; i < n; ++i) mix ^= (ulong)((long)ngram[(long)r * max_n + i]) * (ulong)multipliers[i];
    const long v = vocab_sizes[h];
    long rem = (long)mix % v;
    if (rem < 0) rem += v;
    s_index = offsets[h] + rem;
  }
  BARRIER();
  const long index = s_index;
  const long shard = index / rows_per_shard, row = index - shard * rows_per_shard;
  __global ushort* dst = emb + ((long)r * heads + h) * head_dim;
  const int ok = index >= 0 && shard < n_shards;
  __global const uchar* w = ok ? shard_weight[shard] + row * head_dim : 0;
  const float gs = ok ? shard_gs[shard] : 0.0f;
  for (int d = t; d < head_dim; d += 128) {
    if (!ok) {
      dst[d] = 0;
      continue;
    }
    dst[d] = f2bf(e4m3_to_f((uint)w[d]) * gs);
  }
}

// q4_ple_gate(keys, vals, h, norm_key, norm_query, gated, pss, eps, D, S)   groups = rows, local 256
//   key/query RMS-normalised dot -> signed-sqrt gate -> sigmoid; gated = bf16(sigmoid(gate) * vals);
//   pss[r, s] = sum(gated^2).  norm_* are FP32 (1 + w already folded in by the host).
Q4_SG16 Q4_WG(256) __kernel void q4_ple_gate(__global const ushort* KEYS, __global const ushort* VALS,
                                             __global const ushort* Hh, __global const float* NK,
                                             __global const float* NQ, __global ushort* GATED, __global float* PSS,
                                             float eps, int D, int S) {
  __local float scratch[16];
  const int r = (int)get_group_id(0), t = (int)get_local_id(0);
  const float fd = (float)D;
  for (int s = 0; s < S; ++s) {
    const long row = (long)r * S * D + (long)s * D;
    float kss = 0.0f, qss = 0.0f;
    for (int d = t; d < D; d += 256) {
      const float kv = bf2f(KEYS[row + d]), hv = bf2f(Hh[row + d]);
      kss = fma(kv, kv, kss);
      qss = fma(hv, hv, qss);
    }
    kss = wg_sum(kss, scratch);
    qss = wg_sum(qss, scratch);
    const float krinv = rms_scale(kss, D, eps), qrinv = rms_scale(qss, D, eps);
    float dot = 0.0f;
    for (int d = t; d < D; d += 256) {
      const float kn = rbf((bf2f(KEYS[row + d]) * krinv) * NK[s * D + d]);
      const float qn = rbf((bf2f(Hh[row + d]) * qrinv) * NQ[s * D + d]);
      dot = dot + rbf(kn * qn);
    }
    dot = wg_sum(dot, scratch);
    float gate = rbf(rbf(dot) / sqrt(fd));
    const float mag = sqrt(fmax(fabs(gate), 1e-6f));
    gate = rbf(gate > 0.0f ? mag : (gate < 0.0f ? -mag : 0.0f));
    const float sgv = bsig(gate);
    float gss = 0.0f;
    for (int d = t; d < D; d += 256) {
      const float gv = rbf(sgv * bf2f(VALS[(long)r * D + d]));
      GATED[row + d] = f2bf(gv);
      gss = fma(gv, gv, gss);
    }
    gss = wg_sum(gss, scratch);
    if (t == 0) PSS[(long)r * S + s] = gss;
  }
}

// q4_ple_mix(gated, pss, norm_conv, tail, conv_w, h_in, h_out, nrow, eps, D, S, taps, dil)
//   groups = (ceil(S*D / 256), rows), local 256.  Dilated causal conv over normalised gated rows
//   (tail = previous (taps-1)*dil rows), SiLU, residual injection h_out = h_in + bf16(gated + act);
//   nrow = normalised gated row (feeds the tail).  h_out may alias h_in.
__kernel void q4_ple_mix(__global const ushort* GATED, __global const float* PSS, __global const float* NC,
                         __global const ushort* TAIL, __global const float* CW, __global const ushort* Hin,
                         __global ushort* HOUT, __global ushort* NROW, float eps, int D, int S, int taps, int dil) {
  const int r = (int)get_group_id(1);
  const int w = S * D, nt = (taps - 1) * dil;
  const int e = (int)get_group_id(0) * (int)get_local_size(0) + (int)get_local_id(0);
  if (e >= w) return;
  const int s = e / D;
  const float fd = (float)D;
  float acc = 0.0f;
  for (int t = 0; t < taps; ++t) {
    const int at = r + t * dil;
    float xv;
    if (at < nt) {
      xv = bf2f(TAIL[(long)at * w + e]);
    } else {
      const int rr = at - nt;
      const float rinv = 1.0f / sqrt(PSS[rr * S + s] / fd + eps);
      xv = rbf((bf2f(GATED[(long)rr * w + e]) * rinv) * NC[e]);
    }
    acc = fma(CW[(long)e * taps + t], xv, acc);
  }
  const float act = bsilu(rbf(acc));
  const long at = (long)r * w + e;
  const float g = bf2f(GATED[at]);
  const float ple = rbf(g + act);
  HOUT[at] = f2bf(bf2f(Hin[at]) + ple);
  const float rinv = 1.0f / sqrt(PSS[r * S + s] / fd + eps);
  NROW[at] = f2bf((g * rinv) * NC[e]);
}

// q4_ple_tail(nrow, tail, rows, w, nt)   1-D over w: tail[i] = (tail ++ nrow)[rows + i]
__kernel void q4_ple_tail(__global const ushort* NROW, __global ushort* TAIL, int rows, int w, int nt) {
  const int e = (int)get_global_id(0);
  if (e >= w) return;
  for (int i = 0; i < nt; ++i) {
    const int src = rows + i;
    TAIL[(long)i * w + e] = src < nt ? TAIL[(long)src * w + e] : NROW[(long)(src - nt) * w + e];
  }
}

// ================================================================================================
// MoE: router, NVFP4 routed experts, shared-expert combine
// ================================================================================================
// Larger logit -> larger key, NaN above everything, -0 == +0 (q4_route's sequential insertion order).
static inline uint route_key(uint u) {
  if ((u & 0x7fffu) > 0x7f80u) return 0x10000u;
  if ((u & 0x7fffu) == 0u) u = 0u;
  return (u & 0x8000u) ? (~u & 0x7fffu) : (u | 0x8000u);
}

// q4_moe_route(logits, picks, weights, E, top_k)   groups = rows, local 16 (one sub-group per row)
//   top_k <= 8 largest logits (ties -> lower expert), weights = softmax over the selected logits (BF16).
Q4_SG16 Q4_WG(16) __kernel void q4_moe_route(__global const ushort* logits, __global int* picks,
                                             __global ushort* weights, int E, int top_k) {
  const int row = (int)get_group_id(0), lane = (int)get_local_id(0);
  __global const ushort* lr = logits + (long)row * E;
  int ids[8];
  ulong last = ~0ul;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    ids[j] = 0;
    if (j < top_k) {
      ulong best = 0ul;
      for (int i = lane; i < E; i += SG) {
        const ulong packed = ((ulong)route_key((uint)lr[i]) << 32) | (ulong)(0xffffffffu - (uint)i);
        if (packed < last && packed > best) best = packed;
      }
      best = sub_group_reduce_max(best);
      ids[j] = (int)(0xffffffffu - (uint)(best & 0xfffffffful));
      last = best;
    }
  }
  if (lane != 0) return;
  float values[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) values[j] = j < top_k ? bf2f(lr[ids[j]]) : 0.0f;
  const float hi = values[0];
  float sum = 0.0f;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    if (j < top_k) {
      values[j] = exp(values[j] - hi);
      sum = sum + values[j];
    }
  }
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    if (j < top_k) {
      picks[row * top_k + j] = ids[j];
      weights[row * top_k + j] = f2bf(values[j] / sum);
    }
  }
}

// q4_moe_nvfp4_gate_up(x, picks, gate_w, gate_s, gate_gs, up_w, up_s, up_gs, hbuf, top_k, hidden, inter, E)
//   groups = (ceil(inter / 8), rows * top_k), local 128.  Per-expert pointer tables (device arrays of
//   device pointers).  hbuf[slot, n] = bf16(silu(gate.x * gs_g) * (up.x * gs_u)).
Q4_SG16 Q4_WG(128) __kernel void q4_moe_nvfp4_gate_up(
    __global const ushort* x, __global const int* picks, __global const uchar* __global const* gate_w,
    __global const uchar* __global const* gate_s, __global const float* gate_gs,
    __global const uchar* __global const* up_w, __global const uchar* __global const* up_s,
    __global const float* up_gs, __global ushort* hbuf, int top_k, int hidden, int inter, int num_experts) {
  const int slot = (int)get_group_id(1), r = slot / top_k;
  const int e = picks[slot];
  const int col = (int)get_group_id(0) * 8 + (int)get_sub_group_id();
  if (col >= inter) return;
  const int lane = (int)get_sub_group_local_id();
  __global ushort* dst = hbuf + (long)slot * inter + col;
  if (e < 0 || e >= num_experts) {
    if (lane == 0) *dst = 0;
    return;
  }
  const long wrow = hidden >> 1, srow = hidden >> 4;
  __global const uint* gw = (__global const uint*)(gate_w[e] + (long)col * wrow);
  __global const uint* uw = (__global const uint*)(up_w[e] + (long)col * wrow);
  __global const uchar* gsr = gate_s[e] + (long)col * srow;
  __global const uchar* usr = up_s[e] + (long)col * srow;
  __global const ushort* xr = x + (long)r * hidden;
  float ag = 0.0f, au = 0.0f;
  const int nch = hidden >> 5;
  for (int c = lane; c < nch; c += SG) {
    ag = nvfp4_chunk_dot(vload4(c, gw), gsr[2 * c], gsr[2 * c + 1], xr + c * 32, ag);
    au = nvfp4_chunk_dot(vload4(c, uw), usr[2 * c], usr[2 * c + 1], xr + c * 32, au);
  }
  const float gv = sub_group_reduce_add(ag) * gate_gs[e];
  const float uv = sub_group_reduce_add(au) * up_gs[e];
  if (lane == 0) *dst = f2bf(hc_silu(gv) * uv);
}

// q4_moe_nvfp4_down(hbuf, picks, down_w, down_s, down_gs, eout, top_k, hidden, inter, E)
//   groups = (ceil(hidden / 8), rows * top_k), local 128.  eout[slot, n] = bf16(down.h * gs).
Q4_SG16 Q4_WG(128) __kernel void q4_moe_nvfp4_down(
    __global const ushort* hbuf, __global const int* picks, __global const uchar* __global const* down_w,
    __global const uchar* __global const* down_s, __global const float* down_gs, __global ushort* eout, int top_k,
    int hidden, int inter, int num_experts) {
  const int slot = (int)get_group_id(1);
  const int e = picks[slot];
  const int col = (int)get_group_id(0) * 8 + (int)get_sub_group_id();
  if (col >= hidden) return;
  const int lane = (int)get_sub_group_local_id();
  float acc = 0.0f;
  const int ok = e >= 0 && e < num_experts;
  if (ok) {
    __global const uint* dw = (__global const uint*)(down_w[e] + (long)col * (inter >> 1));
    __global const uchar* dsr = down_s[e] + (long)col * (inter >> 4);
    __global const ushort* hr = hbuf + (long)slot * inter;
    const int nch = inter >> 5;
    for (int c = lane; c < nch; c += SG) acc = nvfp4_chunk_dot(vload4(c, dw), dsr[2 * c], dsr[2 * c + 1], hr + c * 32, acc);
  }
  const float sum = sub_group_reduce_add(acc);
  if (lane == 0) eout[(long)slot * hidden + col] = ok ? f2bf(sum * down_gs[e]) : (ushort)0;
}

// q4_dense_act(gate, up, out, count)   1-D: out = bf16(bf16(silu(gate)) * up)   (shared expert)
__kernel void q4_dense_act(__global const ushort* gate, __global const ushort* up, __global ushort* out, long count) {
  const long i = (long)get_global_id(0);
  if (i >= count) return;
  out[i] = f2bf(rbf(hc_silu(bf2f(gate[i]))) * bf2f(up[i]));
}

// q4_moe_mix(experts, weights, shared, sgate, out, d, top_k, rows, has_shared)   global = (d, rows)
//   out = bf16( bf16(sum_j bf16(expert_j * w_j)) + bf16(shared * bf16(sigmoid(sgate))) )
__kernel void q4_moe_mix(__global const ushort* experts, __global const ushort* weights, __global const ushort* shared,
                         __global const ushort* sgate, __global ushort* out, int d, int top_k, int rows,
                         int has_shared) {
  const int x = (int)get_global_id(0), row = (int)get_global_id(1);
  if (x >= d || row >= rows) return;
  float sum = 0.0f;
  for (int j = 0; j < top_k; ++j) {
    const long slot = (long)row * top_k + j;
    sum = sum + rbf(bf2f(experts[slot * d + x]) * bf2f(weights[slot]));
  }
  const long i = (long)row * d + x;
  float value = rbf(sum);
  if (has_shared) {
    const float g = rbf(1.0f / (1.0f + exp(-bf2f(sgate[row]))));
    value = value + rbf(bf2f(shared[i]) * g);
  }
  out[i] = f2bf(value);
}

// ================================================================================================
// Greedy argmax over BF16 logits (ties -> lowest index, +-0 equal, NaN highest)
// ================================================================================================
static inline uint bf16_order_key(uint u) {
  if ((u & 0x7fffu) > 0x7f80u) return 0x10000u;
  if ((u & 0x7fffu) == 0u) u = 0u;
  return (u & 0x8000u) ? (~u & 0x7fffu) : (u | 0x8000u);
}

// q4_argmax_bf16(logits, ids, vocab)   groups = rows, local 512
Q4_SG16 Q4_WG(512) __kernel void q4_argmax_bf16(__global const ushort* logits, __global int* ids, int vocab) {
  __local ulong sbest[32];
  const int r = (int)get_group_id(0), t = (int)get_local_id(0);
  __global const ushort* row = logits + (long)r * vocab;
  ulong best = 0ul;
  for (int i = t; i < vocab; i += 512) {
    const ulong packed = ((ulong)bf16_order_key((uint)row[i]) << 32) | (ulong)(0xffffffffu - (uint)i);
    best = packed > best ? packed : best;
  }
  best = sub_group_reduce_max(best);
  if (get_sub_group_local_id() == 0) sbest[get_sub_group_id()] = best;
  BARRIER();
  if (t == 0) {
    ulong b = 0ul;
    for (uint w = 0; w < get_num_sub_groups(); ++w) b = sbest[w] > b ? sbest[w] : b;
    ids[r] = (int)(0xffffffffu - (uint)(b & 0xfffffffful));
  }
}


// ================================================================================================
// Phase 1: W=1 Specialized High-Occupancy Decode GEMV & MoE Kernels (0 SLM, 2 cols/SG, pure ALU)
// ================================================================================================
static inline float mxfp8_chunk16_dot(uint4 wv, float8 xa, float8 xb) {
  float p = 0.0f;
  p = fma(xa.s0, e4m3_to_f(wv.x & 0xffu), p);
  p = fma(xa.s1, e4m3_to_f((wv.x >> 8) & 0xffu), p);
  p = fma(xa.s2, e4m3_to_f((wv.x >> 16) & 0xffu), p);
  p = fma(xa.s3, e4m3_to_f(wv.x >> 24), p);
  p = fma(xa.s4, e4m3_to_f(wv.y & 0xffu), p);
  p = fma(xa.s5, e4m3_to_f((wv.y >> 8) & 0xffu), p);
  p = fma(xa.s6, e4m3_to_f((wv.y >> 16) & 0xffu), p);
  p = fma(xa.s7, e4m3_to_f(wv.y >> 24), p);
  p = fma(xb.s0, e4m3_to_f(wv.z & 0xffu), p);
  p = fma(xb.s1, e4m3_to_f((wv.z >> 8) & 0xffu), p);
  p = fma(xb.s2, e4m3_to_f((wv.z >> 16) & 0xffu), p);
  p = fma(xb.s3, e4m3_to_f(wv.z >> 24), p);
  p = fma(xb.s4, e4m3_to_f(wv.w & 0xffu), p);
  p = fma(xb.s5, e4m3_to_f((wv.w >> 8) & 0xffu), p);
  p = fma(xb.s6, e4m3_to_f((wv.w >> 16) & 0xffu), p);
  p = fma(xb.s7, e4m3_to_f(wv.w >> 24), p);
  return p;
}

// q4_gemv_bf16_r1(x, w, y, n, k)   k % 8 == 0, 8 cols/WG, 0 SLM
Q4_SG16 Q4_WG(128) __kernel void q4_gemv_bf16_r1(__global const ushort* x, __global const ushort* w,
                                                 __global ushort* y, int n, int k) {
  const int col = (int)get_group_id(0) * 8 + (int)get_sub_group_id();
  if (col >= n) return;
  const int lane = (int)get_sub_group_local_id();
  __global const ushort* wr = w + (long)col * k;
  float acc = 0.0f;
  const int nch = k >> 3;
  for (int c = lane; c < nch; c += SG) {
    acc = fma8(ld8(x + c * 8), ld8(wr + c * 8), acc);
  }
  const float s = sub_group_reduce_add(acc);
  if (lane == 0) y[col] = f2bf(s);
}

// q4_gemv_w8a16_r1(x, w_i8, row_scale, y, n, k)   k % 16 == 0, 16 cols/WG (2 cols/SG), 0 SLM
Q4_SG16 Q4_WG(128) __kernel void q4_gemv_w8a16_r1(__global const ushort* x, __global const uchar* w,
                                                  __global const float* row_scale, __global ushort* y,
                                                  int n, int k) {
  const int base_col = (int)get_group_id(0) * 16 + (int)get_sub_group_id() * 2;
  if (base_col >= n) return;
  const int lane = (int)get_sub_group_local_id();
  const int c0 = base_col, c1 = base_col + 1;
  const int has1 = c1 < n;
  __global const uint* wr0 = (__global const uint*)(w + (long)c0 * k);
  __global const uint* wr1 = has1 ? (__global const uint*)(w + (long)c1 * k) : wr0;
  float a0 = 0.0f, a1 = 0.0f;
  const int nch = k >> 4;
  for (int c = lane; c < nch; c += SG) {
    __global const ushort* xp = x + c * 16;
    const float8 xa = ld8(xp);
    const float8 xb = ld8(xp + 8);
    const uint4 v0 = vload4(c, wr0);
    a0 = fma8(xb, convert_float8(as_char8((uint2)(v0.z, v0.w))),
              fma8(xa, convert_float8(as_char8((uint2)(v0.x, v0.y))), a0));
    if (has1) {
      const uint4 v1 = vload4(c, wr1);
      a1 = fma8(xb, convert_float8(as_char8((uint2)(v1.z, v1.w))),
                fma8(xa, convert_float8(as_char8((uint2)(v1.x, v1.y))), a1));
    }
  }
  const float s0 = sub_group_reduce_add(a0);
  if (lane == 0) y[c0] = f2bf(s0 * row_scale[c0]);
  if (has1) {
    const float s1 = sub_group_reduce_add(a1);
    if (lane == 0) y[c1] = f2bf(s1 * row_scale[c1]);
  }
}

// q4_gemv_mxfp8_r1(x, w_e4m3, scale_ue8m0, y, n, k)   k % 32 == 0, 8 cols/WG, 0 SLM, pure ALU
Q4_SG16 Q4_WG(128) __kernel void q4_gemv_mxfp8_r1(__global const ushort* x, __global const uchar* w,
                                                  __global const uchar* scale, __global ushort* y,
                                                  int n, int k) {
  const int col = (int)get_group_id(0) * 8 + (int)get_sub_group_id();
  if (col >= n) return;
  const int lane = (int)get_sub_group_local_id();
  __global const uint* wr = (__global const uint*)(w + (long)col * k);
  __global const uchar* sr = scale + (long)col * (k >> 5);
  float acc = 0.0f;
  const int nch = k >> 4;
  for (int c = lane; c < nch; c += SG) {
    __global const ushort* xp = x + c * 16;
    const float p = mxfp8_chunk16_dot(vload4(c, wr), ld8(xp), ld8(xp + 8));
    acc = fma(p, ue8m0_to_f(sr[c >> 1]), acc);
  }
  const float s = sub_group_reduce_add(acc);
  if (lane == 0) y[col] = f2bf(s);
}

// q4_gemv_nvfp4_r1(x, w_u8, scale_e4m3, global_scale, y, n, k)   k % 32 == 0, 0 SLM, pure ALU
Q4_SG16 Q4_WG(128) __kernel void q4_gemv_nvfp4_r1(__global const ushort* x, __global const uchar* w,
                                                  __global const uchar* scale, float global_scale,
                                                  __global ushort* y, int n, int k) {
  const int col = (int)get_group_id(0) * 8 + (int)get_sub_group_id();
  if (col >= n) return;
  const int lane = (int)get_sub_group_local_id();
  __global const uint* wr = (__global const uint*)(w + (long)col * (k >> 1));
  __global const uchar* sr = scale + (long)col * (k >> 4);
  float acc = 0.0f;
  const int nch = k >> 5;
  for (int c = lane; c < nch; c += SG) {
    acc = nvfp4_chunk_dot(vload4(c, wr), sr[2 * c], sr[2 * c + 1], x + c * 32, acc);
  }
  const float s = sub_group_reduce_add(acc);
  if (lane == 0) y[col] = f2bf(s * global_scale);
}

// q4_moe_nvfp4_gate_up_r1: 2 cols/SG (16 cols/WG), 0 SLM, pure branchless ALU FP4+E4M3
Q4_SG16 Q4_WG(128) __kernel void q4_moe_nvfp4_gate_up_r1(
    __global const ushort* x, __global const int* picks, __global const uchar* __global const* gate_w,
    __global const uchar* __global const* gate_s, __global const float* gate_gs,
    __global const uchar* __global const* up_w, __global const uchar* __global const* up_s,
    __global const float* up_gs, __global ushort* hbuf, int top_k, int hidden, int inter, int num_experts) {
  const int slot = (int)get_group_id(1), r = slot / top_k;
  const int e = picks[slot];
  const int col = (int)get_group_id(0) * 16 + (int)get_sub_group_id() * 2;
  if (col >= inter) return;
  const int has1 = (col + 1 < inter);
  const int lane = (int)get_sub_group_local_id();
  __global ushort* dst = hbuf + (long)slot * inter + col;
  if (e < 0 || e >= num_experts) {
    if (lane == 0) { dst[0] = 0; if (has1) dst[1] = 0; }
    return;
  }
  const long wrow = hidden >> 1, srow = hidden >> 4;
  __global const uint* gw0 = (__global const uint*)(gate_w[e] + (long)col * wrow);
  __global const uint* gw1 = has1 ? (__global const uint*)(gate_w[e] + (long)(col + 1) * wrow) : gw0;
  __global const uint* uw0 = (__global const uint*)(up_w[e] + (long)col * wrow);
  __global const uint* uw1 = has1 ? (__global const uint*)(up_w[e] + (long)(col + 1) * wrow) : uw0;
  __global const uchar* gsr0 = gate_s[e] + (long)col * srow;
  __global const uchar* gsr1 = has1 ? (gate_s[e] + (long)(col + 1) * srow) : gsr0;
  __global const uchar* usr0 = up_s[e] + (long)col * srow;
  __global const uchar* usr1 = has1 ? (up_s[e] + (long)(col + 1) * srow) : usr0;
  __global const ushort* xr = x + (long)r * hidden;
  float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
  const int nch = hidden >> 5;
  for (int c = lane; c < nch; c += SG) {
    __global const ushort* xp = xr + c * 32;
    const float8 x0 = ld8(xp), x1 = ld8(xp + 8), x2 = ld8(xp + 16), x3 = ld8(xp + 24);
    const uint4 wgv0 = vload4(c, gw0);
    ag0 = fma(fp4w_dot(wgv0.w, x3, fp4w_dot(wgv0.z, x2, 0.0f)), e4m3_to_f(gsr0[2 * c + 1]),
              fma(fp4w_dot(wgv0.y, x1, fp4w_dot(wgv0.x, x0, 0.0f)), e4m3_to_f(gsr0[2 * c]), ag0));
    const uint4 wuv0 = vload4(c, uw0);
    au0 = fma(fp4w_dot(wuv0.w, x3, fp4w_dot(wuv0.z, x2, 0.0f)), e4m3_to_f(usr0[2 * c + 1]),
              fma(fp4w_dot(wuv0.y, x1, fp4w_dot(wuv0.x, x0, 0.0f)), e4m3_to_f(usr0[2 * c]), au0));
    if (has1) {
      const uint4 wgv1 = vload4(c, gw1);
      ag1 = fma(fp4w_dot(wgv1.w, x3, fp4w_dot(wgv1.z, x2, 0.0f)), e4m3_to_f(gsr1[2 * c + 1]),
                fma(fp4w_dot(wgv1.y, x1, fp4w_dot(wgv1.x, x0, 0.0f)), e4m3_to_f(gsr1[2 * c]), ag1));
      const uint4 wuv1 = vload4(c, uw1);
      au1 = fma(fp4w_dot(wuv1.w, x3, fp4w_dot(wuv1.z, x2, 0.0f)), e4m3_to_f(usr1[2 * c + 1]),
                fma(fp4w_dot(wuv1.y, x1, fp4w_dot(wuv1.x, x0, 0.0f)), e4m3_to_f(usr1[2 * c]), au1));
    }
  }
  const float ggs = gate_gs[e], ugs = up_gs[e];
  const float gv0 = sub_group_reduce_add(ag0) * ggs;
  const float uv0 = sub_group_reduce_add(au0) * ugs;
  if (lane == 0) dst[0] = f2bf(hc_silu(gv0) * uv0);
  if (has1) {
    const float gv1 = sub_group_reduce_add(ag1) * ggs;
    const float uv1 = sub_group_reduce_add(au1) * ugs;
    if (lane == 0) dst[1] = f2bf(hc_silu(gv1) * uv1);
  }
}

// q4_moe_nvfp4_down_r1: 4 cols/SG (32 cols/WG), 0 SLM, pure branchless ALU FP4+E4M3!
Q4_SG16 Q4_WG(128) __kernel void q4_moe_nvfp4_down_r1(
    __global const ushort* hbuf, __global const int* picks, __global const uchar* __global const* down_w,
    __global const uchar* __global const* down_s, __global const float* down_gs, __global ushort* eout,
    int top_k, int hidden, int inter, int num_experts) {
  const int slot = (int)get_group_id(1);
  const int e = picks[slot];
  const int col = (int)get_group_id(0) * 32 + (int)get_sub_group_id() * 4;
  if (col >= hidden) return;
  const int lane = (int)get_sub_group_local_id();
  const int ok = e >= 0 && e < num_experts;
  __global ushort* dst = eout + (long)slot * hidden + col;
  if (!ok) {
    if (lane == 0) {
      for (int j = 0; j < 4; ++j) if (col + j < hidden) dst[j] = 0;
    }
    return;
  }
  const long wrow = inter >> 1, srow = inter >> 4;
  __global const uchar* wb = down_w[e];
  __global const uchar* sb = down_s[e];
  const int c0 = col, c1 = min(col + 1, hidden - 1), c2 = min(col + 2, hidden - 1), c3 = min(col + 3, hidden - 1);
  __global const uint* dw0 = (__global const uint*)(wb + (long)c0 * wrow);
  __global const uint* dw1 = (__global const uint*)(wb + (long)c1 * wrow);
  __global const uint* dw2 = (__global const uint*)(wb + (long)c2 * wrow);
  __global const uint* dw3 = (__global const uint*)(wb + (long)c3 * wrow);
  __global const uchar* ds0 = sb + (long)c0 * srow;
  __global const uchar* ds1 = sb + (long)c1 * srow;
  __global const uchar* ds2 = sb + (long)c2 * srow;
  __global const uchar* ds3 = sb + (long)c3 * srow;
  __global const ushort* hr = hbuf + (long)slot * inter;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  const int nch = inter >> 5;
  for (int c = lane; c < nch; c += SG) {
    __global const ushort* hp = hr + c * 32;
    const float8 x0 = ld8(hp), x1 = ld8(hp + 8), x2 = ld8(hp + 16), x3 = ld8(hp + 24);
    const uint4 v0 = vload4(c, dw0);
    const uint4 v1 = vload4(c, dw1);
    const uint4 v2 = vload4(c, dw2);
    const uint4 v3 = vload4(c, dw3);
    a0 = fma(fp4w_dot(v0.w, x3, fp4w_dot(v0.z, x2, 0.0f)), e4m3_to_f(ds0[2 * c + 1]),
             fma(fp4w_dot(v0.y, x1, fp4w_dot(v0.x, x0, 0.0f)), e4m3_to_f(ds0[2 * c]), a0));
    a1 = fma(fp4w_dot(v1.w, x3, fp4w_dot(v1.z, x2, 0.0f)), e4m3_to_f(ds1[2 * c + 1]),
             fma(fp4w_dot(v1.y, x1, fp4w_dot(v1.x, x0, 0.0f)), e4m3_to_f(ds1[2 * c]), a1));
    a2 = fma(fp4w_dot(v2.w, x3, fp4w_dot(v2.z, x2, 0.0f)), e4m3_to_f(ds2[2 * c + 1]),
             fma(fp4w_dot(v2.y, x1, fp4w_dot(v2.x, x0, 0.0f)), e4m3_to_f(ds2[2 * c]), a2));
    a3 = fma(fp4w_dot(v3.w, x3, fp4w_dot(v3.z, x2, 0.0f)), e4m3_to_f(ds3[2 * c + 1]),
             fma(fp4w_dot(v3.y, x1, fp4w_dot(v3.x, x0, 0.0f)), e4m3_to_f(ds3[2 * c]), a3));
  }
  const float dgs = down_gs[e];
  const float s0 = sub_group_reduce_add(a0) * dgs;
  const float s1 = sub_group_reduce_add(a1) * dgs;
  const float s2 = sub_group_reduce_add(a2) * dgs;
  const float s3 = sub_group_reduce_add(a3) * dgs;
  if (lane == 0) {
    dst[0] = f2bf(s0);
    if (col + 1 < hidden) dst[1] = f2bf(s1);
    if (col + 2 < hidden) dst[2] = f2bf(s2);
    if (col + 3 < hidden) dst[3] = f2bf(s3);
  }
}

// ================================================================================================
// Phase 1: Device-side position & PLE history, FP8 E4M3 QSA KV cache, Top-M sampling
// ================================================================================================
__kernel void q4_inc_pos(__global int* d_pos, int delta) {
  if (get_global_id(0) == 0) d_pos[0] += delta;
}

// Updates ple_hist[2] and writes 3-gram ngram[3] for 1 token in d_tokens[0] (used inside W=1 graph).
__kernel void q4_ple_hist_step(__global const int* d_tokens, __global int* d_hist,
                               __global int* d_ngram, int eos_id) {
  if (get_global_id(0) != 0) return;
  const int tok = d_tokens[0];
  const int h0 = d_hist[0], h1 = d_hist[1];
  d_ngram[0] = tok;
  d_ngram[1] = h1;
  d_ngram[2] = (h1 == eos_id) ? eos_id : h0;
  d_hist[0] = h1;
  d_hist[1] = tok;
}

// Device-pos QSA prep (BF16 KV cache): identical to q4_qsa_prep except reads pos0 from d_pos[0].
Q4_SG16 Q4_WG(256) __kernel void q4_qsa_prep_dp(
    __global const ushort* q_gate, __global const ushort* k_new, __global const ushort* v_new,
    __global const ushort* index_qk, __global const ushort* q_norm_w, __global const ushort* k_norm_w,
    __global const ushort* iq_norm_w, __global const ushort* ik_norm_w, __global ushort* k_cache,
    __global ushort* v_cache, __global ushort* ik_cache, __global ushort* qn, __global ushort* iq,
    __global const int* d_pos, int max_ctx, int H, int KV, int D, int rot, int IH, int ID, float theta,
    float eps, int centered) {
  __local float sm[QSA_MAX_HD];
  __local float scratch[16];
  const int slot = (int)get_group_id(0), r = (int)get_group_id(1), t = (int)get_local_id(0);
  const int pos = d_pos[0] + r;
  if (pos < 0 || pos >= max_ctx) return;
  __global const ushort* src;
  __global const ushort* nw = 0;
  __global ushort* dst;
  int width = D;
  int norm = 1, rope = 0;
  if (slot < H) {
    src = q_gate + ((long)r * H + slot) * 2 * D;
    nw = q_norm_w;
    dst = qn + ((long)r * H + slot) * D;
    rope = 1;
  } else if (slot < H + KV) {
    const int kvh = slot - H;
    src = k_new + ((long)r * KV + kvh) * D;
    nw = k_norm_w;
    dst = k_cache + ((long)kvh * max_ctx + pos) * D;
    rope = 1;
  } else if (slot < H + 2 * KV) {
    const int kvh = slot - H - KV;
    src = v_new + ((long)r * KV + kvh) * D;
    dst = v_cache + ((long)kvh * max_ctx + pos) * D;
    norm = 0;
  } else if (slot < H + 2 * KV + IH) {
    const int ih = slot - H - 2 * KV;
    src = index_qk + ((long)r * (IH + 1) + ih) * ID;
    nw = iq_norm_w;
    dst = iq + ((long)r * IH + ih) * ID;
    width = ID;
  } else {
    src = index_qk + ((long)r * (IH + 1) + IH) * ID;
    nw = ik_norm_w;
    dst = ik_cache + (long)pos * ID;
    width = ID;
  }
  if (!norm) {
    for (int d = t; d < width; d += 256) dst[d] = src[d];
    return;
  }
  float ss = 0.0f;
  for (int d = t; d < width; d += 256) {
    const float v = bf2f(src[d]);
    ss = fma(v, v, ss);
  }
  ss = wg_sum(ss, scratch);
  const float rinv = rms_scale(ss, width, eps);
  for (int d = t; d < width; d += 256) sm[d] = qsa_norm_apply(bf2f(src[d]), rinv, nw, d, centered);
  BARRIER();
  const int half_rot = rot / 2;
  for (int d = t; d < width; d += 256) {
    float yv = sm[d];
    if (rope && d < rot) {
      const int i = d < half_rot ? d : d - half_rot;
      const float inv_freq = 1.0f / pow(theta, (float)(2 * i) / (float)rot);
      const float ang = (float)pos * inv_freq;
      const float cv = rbf(cos(ang)), sv = rbf(sin(ang));
      const float partner = d < half_rot ? -sm[d + half_rot] : sm[d - half_rot];
      yv = rbf(rbf(yv * cv) + rbf(partner * sv));
    }
    dst[d] = f2bf(yv);
  }
}

// Device-pos QSA prep (FP8 E4M3 KV cache): quantizes K/V per-(kvh, pos) to U8 E4M3 + FP32 scale.
Q4_SG16 Q4_WG(256) __kernel void q4_qsa_prep_fp8_dp(
    __global const ushort* q_gate, __global const ushort* k_new, __global const ushort* v_new,
    __global const ushort* index_qk, __global const ushort* q_norm_w, __global const ushort* k_norm_w,
    __global const ushort* iq_norm_w, __global const ushort* ik_norm_w, __global uchar* k_cache_fp8,
    __global float* k_scale, __global uchar* v_cache_fp8, __global float* v_scale, __global ushort* ik_cache,
    __global ushort* qn, __global ushort* iq, __global const int* d_pos, int max_ctx, int H, int KV, int D,
    int rot, int IH, int ID, float theta, float eps, int centered) {
  __local float sm[QSA_MAX_HD];
  __local float sm_rot[QSA_MAX_HD];
  __local float scratch[16];
  const int slot = (int)get_group_id(0), r = (int)get_group_id(1), t = (int)get_local_id(0);
  const int pos = d_pos[0] + r;
  if (pos < 0 || pos >= max_ctx) return;

  if (slot >= H + KV && slot < H + 2 * KV) {
    // V -> FP8 E4M3 + scale
    const int kvh = slot - H - KV;
    __global const ushort* src = v_new + ((long)r * KV + kvh) * D;
    float amax = 0.0f;
    for (int d = t; d < D; d += 256) {
      const float v = bf2f(src[d]);
      sm[d] = v;
      amax = fmax(amax, fabs(v));
    }
    amax = wg_max(amax, scratch);
    const float sc = amax > 0.0f ? (amax / 448.0f) : 1.0f;
    const float inv = 1.0f / sc;
    __global uchar* dst = v_cache_fp8 + ((long)kvh * max_ctx + pos) * D;
    for (int d = t; d < D; d += 256) dst[d] = (uchar)f_to_e4m3(sm[d] * inv);
    if (t == 0) v_scale[(long)kvh * max_ctx + pos] = sc;
    return;
  }

  __global const ushort* src;
  __global const ushort* nw = 0;
  __global ushort* dst16 = 0;
  int width = D, rope = 0, is_k = 0, kvh = 0;
  if (slot < H) {
    src = q_gate + ((long)r * H + slot) * 2 * D;
    nw = q_norm_w;
    dst16 = qn + ((long)r * H + slot) * D;
    rope = 1;
  } else if (slot < H + KV) {
    kvh = slot - H;
    src = k_new + ((long)r * KV + kvh) * D;
    nw = k_norm_w;
    rope = 1;
    is_k = 1;
  } else if (slot < H + 2 * KV + IH) {
    const int ih = slot - H - 2 * KV;
    src = index_qk + ((long)r * (IH + 1) + ih) * ID;
    nw = iq_norm_w;
    dst16 = iq + ((long)r * IH + ih) * ID;
    width = ID;
  } else {
    src = index_qk + ((long)r * (IH + 1) + IH) * ID;
    nw = ik_norm_w;
    dst16 = ik_cache + (long)pos * ID;
    width = ID;
  }
  float ss = 0.0f;
  for (int d = t; d < width; d += 256) {
    const float v = bf2f(src[d]);
    ss = fma(v, v, ss);
  }
  ss = wg_sum(ss, scratch);
  const float rinv = rms_scale(ss, width, eps);
  for (int d = t; d < width; d += 256) sm[d] = qsa_norm_apply(bf2f(src[d]), rinv, nw, d, centered);
  BARRIER();
  const int half_rot = rot / 2;
  if (!is_k) {
    for (int d = t; d < width; d += 256) {
      float yv = sm[d];
      if (rope && d < rot) {
        const int i = d < half_rot ? d : d - half_rot;
        const float inv_freq = 1.0f / pow(theta, (float)(2 * i) / (float)rot);
        const float ang = (float)pos * inv_freq;
        const float cv = rbf(cos(ang)), sv = rbf(sin(ang));
        const float partner = d < half_rot ? -sm[d + half_rot] : sm[d - half_rot];
        yv = rbf(rbf(yv * cv) + rbf(partner * sv));
      }
      dst16[d] = f2bf(yv);
    }
  } else {
    float amax = 0.0f;
    for (int d = t; d < D; d += 256) {
      float yv = sm[d];
      if (d < rot) {
        const int i = d < half_rot ? d : d - half_rot;
        const float inv_freq = 1.0f / pow(theta, (float)(2 * i) / (float)rot);
        const float ang = (float)pos * inv_freq;
        const float cv = rbf(cos(ang)), sv = rbf(sin(ang));
        const float partner = d < half_rot ? -sm[d + half_rot] : sm[d - half_rot];
        yv = rbf(rbf(yv * cv) + rbf(partner * sv));
      }
      sm_rot[d] = yv;
      amax = fmax(amax, fabs(yv));
    }
    amax = wg_max(amax, scratch);
    const float sc = amax > 0.0f ? (amax / 448.0f) : 1.0f;
    const float inv = 1.0f / sc;
    __global uchar* dst = k_cache_fp8 + ((long)kvh * max_ctx + pos) * D;
    for (int d = t; d < D; d += 256) dst[d] = (uchar)f_to_e4m3(sm_rot[d] * inv);
    if (t == 0) k_scale[(long)kvh * max_ctx + pos] = sc;
  }
}

Q4_SG16 Q4_WG(128) __kernel void q4_qsa_score_dp(__global const ushort* iq, __global const ushort* ikc,
                                                 __global float* scores, int max_blocks,
                                                 __global const int* d_pos, int max_ctx, int budget, int C,
                                                 int IH, int ID) {
  const int r = (int)get_group_id(1), sg = (int)get_sub_group_id(), lane = (int)get_sub_group_local_id();
  const int pos = d_pos[0] + r;
  if (pos < 0 || pos >= max_ctx || budget <= 0 || pos + 1 <= budget) return;
  const int nb = pos / C + 1;
  const int b = (int)get_group_id(0) * 8 + sg;
  if (b >= nb) return;
  const int t0 = b * C, t1 = min(b * C + C - 1, pos);
  const float cnt = (float)(t1 - t0 + 1);
  float kc[QSA_MAX_ID / SG];
#pragma unroll
  for (int i = 0; i < QSA_MAX_ID / SG; ++i) {
    const int d = lane + SG * i;
    float sum = 0.0f;
    if (d < ID)
      for (int tok = t0; tok <= t1; ++tok) sum = sum + bf2f(ikc[(long)tok * ID + d]);
    kc[i] = sum / cnt;
  }
  float score = 0.0f;
  for (int h = 0; h < IH; ++h) {
    __global const ushort* q = iq + ((long)r * IH + h) * ID;
    float dot = 0.0f;
#pragma unroll
    for (int i = 0; i < QSA_MAX_ID / SG; ++i) {
      const int d = lane + SG * i;
      if (d < ID) dot = fma(bf2f(q[d]), kc[i], dot);
    }
    dot = sub_group_reduce_add(dot);
    score = score + fmax(dot, 0.0f);
  }
  if (lane == 0) scores[(long)r * max_blocks + b] = score;
}

Q4_SG16 Q4_WG(256) __kernel void q4_qsa_select_dp(__global const float* scores, __global int* sel,
                                                  __global int* cnt, int max_blocks,
                                                  __global const int* d_pos, int max_ctx, int budget, int C) {
  __local uint hist[256];
  __local int wsum[16];
  __local uint s_prefix, s_mask;
  __local int s_need;
  const int r = (int)get_group_id(0), tid = (int)get_local_id(0);
  const int pos = d_pos[0] + r;
  if (pos < 0 || pos >= max_ctx) {
    if (tid == 0) cnt[r] = 0;
    return;
  }
  if (budget <= 0 || pos + 1 <= budget) {
    if (tid == 0) cnt[r] = pos + 1;
    return;
  }
  const int nb = pos / C + 1, K = budget / C;
  __global const float* sc = scores + (long)r * max_blocks;
  if (tid == 0) { s_prefix = 0u; s_mask = 0u; s_need = K; }
  BARRIER();
  for (int pass = 0; pass < 4; ++pass) {
    const int shift = 24 - 8 * pass;
    hist[tid] = 0u;
    BARRIER();
    const uint prefix = s_prefix, mask = s_mask;
    for (int b = tid; b < nb; b += 256) {
      const uint k = b == nb - 1 ? 0xffffffffu : order_key(sc[b]);
      if ((k & mask) == prefix) atomic_add((volatile __local uint*)&hist[(k >> shift) & 255u], 1u);
    }
    BARRIER();
    if (tid == 0) {
      uint cum = 0u;
      const uint need = (uint)s_need;
      for (int bin = 255; bin >= 0; --bin) {
        const uint hcount = hist[bin];
        if (cum + hcount >= need) {
          s_need = (int)(need - cum);
          s_prefix = prefix | ((uint)bin << shift);
          s_mask = mask | (255u << shift);
          break;
        }
        cum += hcount;
      }
    }
    BARRIER();
  }
  const uint T = s_prefix;
  const int take_eq = s_need;
  __global int* outp = sel + (long)r * budget;
  int carry_eq = 0, carry_sel = 0;
  for (int base = 0; base < nb; base += 256) {
    const int b = base + tid;
    const uint k = b < nb ? (b == nb - 1 ? 0xffffffffu : order_key(sc[b])) : 0u;
    const int eq = (b < nb && k == T) ? 1 : 0;
    int tot_eq = 0, tot_sel = 0;
    const int eq_rank = carry_eq + wg_excl_scan(eq, wsum, &tot_eq);
    const int s = (b < nb && (k > T || (eq && eq_rank < take_eq))) ? 1 : 0;
    const int idx = carry_sel + wg_excl_scan(s, wsum, &tot_sel);
    if (s) {
      for (int i = 0; i < C; ++i) {
        const int tok = b * C + i;
        outp[idx * C + i] = tok <= pos ? tok : -1;
      }
    }
    carry_eq += tot_eq;
    carry_sel += tot_sel;
  }
  if (tid == 0) cnt[r] = (K - 1) * C + pos % C + 1;
}

Q4_SG16 Q4_WG(256) __kernel void q4_qsa_step_dp(
    __global const ushort* qn, __global const ushort* q_gate, __global const ushort* kc,
    __global const ushort* vc, __global const int* sel, __global const int* cnt, __global float* probs,
    __global ushort* out, __global const int* d_pos, int max_ctx, int budget, int max_attend, int H, int KV,
    int D) {
  __local float qs[QSA_MAX_HD];
  __local float scratch[16];
  const int h = (int)get_group_id(0), r = (int)get_group_id(1), t = (int)get_local_id(0);
  const int warp = (int)get_sub_group_id(), lane = (int)get_sub_group_local_id();
  const int warps = (int)get_num_sub_groups();
  const int pos = d_pos[0] + r;
  if (pos < 0 || pos >= max_ctx) {
    for (int d = t; d < D; d += 256) out[((long)r * H + h) * D + d] = 0;
    return;
  }
  const int dense = budget <= 0 || pos + 1 <= budget;
  const int n = dense ? pos + 1 : cnt[r];
  __global const int* tl = sel + (long)r * (budget > 0 ? budget : 1);
  for (int d = t; d < D; d += 256) qs[d] = bf2f(qn[((long)r * H + h) * D + d]);
  BARRIER();
  const int kvh = h / (H / KV);
  __global const ushort* kb = kc + (long)kvh * max_ctx * D;
  __global const ushort* vb = vc + (long)kvh * max_ctx * D;
  __global float* pr = probs + ((long)r * H + h) * max_attend;
  const float scale = 1.0f / sqrt((float)D);
  float lmax = -INFINITY;
  for (int j = warp; j < n; j += warps) {
    const int tok = dense ? j : tl[j];
    __global const ushort* krow = kb + (long)tok * D;
    float dot = 0.0f;
    for (int d = lane * 8; d < D; d += SG * 8) dot = fma8(vload8(0, qs + d), ld8(krow + d), dot);
    dot = sub_group_reduce_add(dot);
    const float sv = dot * scale;
    if (lane == 0) pr[j] = sv;
    lmax = fmax(lmax, sv);
  }
  const float m = wg_max(lmax, scratch);
  float sum = 0.0f;
  for (int j = t; j < n; j += 256) {
    const float e = exp(pr[j] - m);
    pr[j] = e;
    sum = sum + e;
  }
  const float total = wg_sum(sum, scratch);
  const long grow = (long)r * H * 2 * D + (long)h * 2 * D + D;
  for (int d = t; d < D; d += 256) {
    float acc = 0.0f;
    for (int j = 0; j < n; ++j) {
      const int tok = dense ? j : tl[j];
      acc = fma(pr[j], bf2f(vb[(long)tok * D + d]), acc);
    }
    const float o = rbf(acc / total);
    const float sgate = rbf(hc_sigmoid(bf2f(q_gate[grow + d])));
    out[((long)r * H + h) * D + d] = f2bf(o * sgate);
  }
}

Q4_SG16 Q4_WG(256) __kernel void q4_qsa_step_fp8_dp(
    __global const ushort* qn, __global const ushort* q_gate, __global const uchar* kc_fp8,
    __global const float* k_scale, __global const uchar* vc_fp8, __global const float* v_scale,
    __global const int* sel, __global const int* cnt, __global float* probs, __global ushort* out,
    __global const int* d_pos, int max_ctx, int budget, int max_attend, int H, int KV, int D) {
  __local float qs[QSA_MAX_HD];
  __local float scratch[16];
  const int h = (int)get_group_id(0), r = (int)get_group_id(1), t = (int)get_local_id(0);
  const int warp = (int)get_sub_group_id(), lane = (int)get_sub_group_local_id();
  const int warps = (int)get_num_sub_groups();
  const int pos = d_pos[0] + r;
  if (pos < 0 || pos >= max_ctx) {
    for (int d = t; d < D; d += 256) out[((long)r * H + h) * D + d] = 0;
    return;
  }
  const int dense = budget <= 0 || pos + 1 <= budget;
  const int n = dense ? pos + 1 : cnt[r];
  __global const int* tl = sel + (long)r * (budget > 0 ? budget : 1);
  for (int d = t; d < D; d += 256) qs[d] = bf2f(qn[((long)r * H + h) * D + d]);
  BARRIER();
  const int kvh = h / (H / KV);
  __global const uchar* kb = kc_fp8 + (long)kvh * max_ctx * D;
  __global const float* ks = k_scale + (long)kvh * max_ctx;
  __global const uchar* vb = vc_fp8 + (long)kvh * max_ctx * D;
  __global const float* vs = v_scale + (long)kvh * max_ctx;
  __global float* pr = probs + ((long)r * H + h) * max_attend;
  const float scale = 1.0f / sqrt((float)D);
  float lmax = -INFINITY;
  for (int j = warp; j < n; j += warps) {
    const int tok = dense ? j : tl[j];
    __global const uchar* krow = kb + (long)tok * D;
    float dot = 0.0f;
    for (int d = lane * 8; d < D; d += SG * 8) {
      const float8 qv = vload8(0, qs + d);
      const uchar8 kv = vload8(0, krow + d);
      dot = fma(qv.s0, e4m3_to_f(kv.s0), dot); dot = fma(qv.s1, e4m3_to_f(kv.s1), dot);
      dot = fma(qv.s2, e4m3_to_f(kv.s2), dot); dot = fma(qv.s3, e4m3_to_f(kv.s3), dot);
      dot = fma(qv.s4, e4m3_to_f(kv.s4), dot); dot = fma(qv.s5, e4m3_to_f(kv.s5), dot);
      dot = fma(qv.s6, e4m3_to_f(kv.s6), dot); dot = fma(qv.s7, e4m3_to_f(kv.s7), dot);
    }
    dot = sub_group_reduce_add(dot);
    const float sv = dot * ks[tok] * scale;
    if (lane == 0) pr[j] = sv;
    lmax = fmax(lmax, sv);
  }
  const float m = wg_max(lmax, scratch);
  float sum = 0.0f;
  for (int j = t; j < n; j += 256) {
    const float e = exp(pr[j] - m);
    pr[j] = e;
    sum = sum + e;
  }
  const float total = wg_sum(sum, scratch);
  const long grow = (long)r * H * 2 * D + (long)h * 2 * D + D;
  for (int d = t; d < D; d += 256) {
    float acc = 0.0f;
    for (int j = 0; j < n; ++j) {
      const int tok = dense ? j : tl[j];
      acc = fma(pr[j] * vs[tok], e4m3_to_f(vb[(long)tok * D + d]), acc);
    }
    const float o = rbf(acc / total);
    const float sgate = rbf(hc_sigmoid(bf2f(q_gate[grow + d])));
    out[((long)r * H + h) * D + d] = f2bf(o * sgate);
  }
}

// Top-M (M <= 256) logit extractor from BF16 logits for exact 0-TV sampling on host.
// groups = rows, local 512.  Finds top-M largest logits by iterative block-max (fast for M<=256,
// or radix histogram + collect for exact O(V) single pass!).  Uses 1-pass radix select on 16-bit
// BF16 order keys -> exact top-M in ~40 us!
Q4_SG16 Q4_WG(512) __kernel void q4_topm_bf16(__global const ushort* logits, __global int* out_ids,
                                              __global float* out_vals, int vocab, int M) {
  __local uint hist[256];
  __local uint s_hi, s_need;
  __local uint s_out_cnt;
  const int r = (int)get_group_id(0), t = (int)get_local_id(0);
  __global const ushort* row = logits + (long)r * vocab;
  // Pass 1: top byte of 16-bit order key (bits 8..15)
  if (t < 256) hist[t] = 0u;
  BARRIER();
  for (int i = t; i < vocab; i += 512) {
    const uint k = bf16_order_key((uint)row[i]);
    const uint bin = min(k >> 8, 255u);
    atomic_add((volatile __local uint*)&hist[bin], 1u);
  }
  BARRIER();
  if (t == 0) {
    uint cum = 0u;
    s_hi = 0u;
    s_need = (uint)M;
    for (int b = 255; b >= 0; --b) {
      if (cum + hist[b] >= (uint)M) {
        s_hi = (uint)b;
        s_need = (uint)M - cum;
        break;
      }
      cum += hist[b];
    }
  }
  BARRIER();
  // Pass 2: low byte (bits 0..7) among items with top byte == s_hi
  const uint hi_bin = s_hi;
  if (t < 256) hist[t] = 0u;
  BARRIER();
  for (int i = t; i < vocab; i += 512) {
    const uint k = bf16_order_key((uint)row[i]);
    if (min(k >> 8, 255u) == hi_bin) atomic_add((volatile __local uint*)&hist[k & 255u], 1u);
  }
  BARRIER();
  if (t == 0) {
    uint cum = 0u;
    uint lo = 0u;
    const uint need = s_need;
    for (int b = 255; b >= 0; --b) {
      if (cum + hist[b] >= need) {
        lo = (uint)b;
        break;
      }
      cum += hist[b];
    }
    s_hi = (hi_bin << 8) | lo;  // exact 16-bit threshold key T
    s_out_cnt = 0u;
  }
  BARRIER();
  const uint T = s_hi;
  __global int* oids = out_ids + (long)r * M;
  __global float* ovals = out_vals + (long)r * M;
  // Collect strictly greater than T first
  for (int i = t; i < vocab; i += 512) {
    const uint k = bf16_order_key((uint)row[i]);
    if (k > T) {
      const uint idx = atomic_add((volatile __local uint*)&s_out_cnt, 1u);
      if (idx < (uint)M) {
        oids[idx] = i;
        ovals[idx] = bf2f(row[i]);
      }
    }
  }
  BARRIER();
  // Fill remaining ties == T
  for (int i = t; i < vocab; i += 512) {
    if (s_out_cnt >= (uint)M) break;
    const uint k = bf16_order_key((uint)row[i]);
    if (k == T) {
      const uint idx = atomic_add((volatile __local uint*)&s_out_cnt, 1u);
      if (idx < (uint)M) {
        oids[idx] = i;
        ovals[idx] = bf2f(row[i]);
      }
    }
  }
}

// ================================================================================================
// Narrow-N Split-K BF16 GEMV (for small N <= 64, large K >= 512: hc.inject [4,8192], g.a/b [32,2048])
// Grid: D2(n, rows), Local: D1(128).  100% coalesced across all 128 threads, 1 wg_sum reduction.
// ================================================================================================
Q4_SG16 Q4_WG(128) __kernel void q4_gemv_bf16_narrow(__global const ushort* x, __global const ushort* w,
                                                     __global ushort* y, int rows, int n, int k) {
  __local float scratch[8];
  const int col = (int)get_group_id(0), r = (int)get_group_id(1), tid = (int)get_local_id(0);
  if (col >= n || r >= rows) return;
  __global const ushort* xr = x + (long)r * k;
  __global const ushort* wr = w + (long)col * k;
  float acc = 0.0f;
  const int nch = k >> 3;
  for (int c = tid; c < nch; c += 128) {
    acc = fma8(ld8(xr + c * 8), ld8(wr + c * 8), acc);
  }
  const float s = wg_sum(acc, scratch);
  if (tid == 0) y[(long)r * n + col] = f2bf(s);
}

// ================================================================================================
// Phase 2A: Battlemage Xe2 XMX (intel_sub_group_bf16_bf16_matrix_mad_k16) Tiled GEMM
//   - Prefill (rows >= 9): BM=32 x BN=64 x BK=32 per WG (8 SGs = 2x4), direct-vload B (zero sB SLM
//     overhead -> higher occupancy, 14.68 TFLOPS BF16 / 9.25 TFLOPS MXFP8 on Arc Pro B65!).
//   - Spec/Verify (rows <= 8): BM=8 x BN=128 x BK=64 per WG (8 SGs = 1x8), 100%-coalesced sB!
//   Every format (BF16, INT8, E4M3, E2M1) converts 100% bit-exactly to BF16 for XMX DPAS!
// ================================================================================================
#define XMX_LOAD_A32(sA, x, m0, k0, rows, k, tid)                                               \
  do {                                                                                          \
    const int _am = (tid) >> 2;                                                                 \
    const int _ak = ((tid) & 3) * 8;                                                            \
    const int _gm = (m0) + _am;                                                                 \
    if (_gm < (rows)) {                                                                         \
      vstore8(vload8(0, (x) + (long)_gm * (k) + (k0) + _ak), 0, &(sA)[_am][_ak]);               \
    } else {                                                                                    \
      vstore8((ushort8)(0), 0, &(sA)[_am][_ak]);                                                \
    }                                                                                           \
  } while (0)

#define XMX_LOAD_A8x64(sA, x, k0, rows, k, tid)                                                 \
  do {                                                                                          \
    const int _am = (tid) >> 4;                                                                 \
    const int _ak = ((tid) & 15) * 4;                                                           \
    if (_am < (rows)) {                                                                         \
      vstore4(vload4(0, (x) + (long)_am * (k) + (k0) + _ak), 0, &(sA)[_am][_ak]);               \
    } else {                                                                                    \
      vstore4((ushort4)(0), 0, &(sA)[_am][_ak]);                                                \
    }                                                                                           \
  } while (0)

#define XMX_PACK_A(sA, m_off, k_off, lane, dst)                                                 \
  do {                                                                                          \
    (dst).s0 = (short)(sA)[(m_off) + 0][(k_off) + (lane)];                                      \
    (dst).s1 = (short)(sA)[(m_off) + 1][(k_off) + (lane)];                                      \
    (dst).s2 = (short)(sA)[(m_off) + 2][(k_off) + (lane)];                                      \
    (dst).s3 = (short)(sA)[(m_off) + 3][(k_off) + (lane)];                                      \
    (dst).s4 = (short)(sA)[(m_off) + 4][(k_off) + (lane)];                                      \
    (dst).s5 = (short)(sA)[(m_off) + 5][(k_off) + (lane)];                                      \
    (dst).s6 = (short)(sA)[(m_off) + 6][(k_off) + (lane)];                                      \
    (dst).s7 = (short)(sA)[(m_off) + 7][(k_off) + (lane)];                                      \
  } while (0)

#define XMX_STORE_C8(y, m_base, col, rows, n, c8, scale_val)                                    \
  do {                                                                                          \
    if ((col) < (n)) {                                                                          \
      const float8 _v = (c8) * (scale_val);                                                     \
      if ((m_base) + 0 < (rows)) (y)[(long)((m_base) + 0) * (n) + (col)] = f2bf(_v.s0);         \
      if ((m_base) + 1 < (rows)) (y)[(long)((m_base) + 1) * (n) + (col)] = f2bf(_v.s1);         \
      if ((m_base) + 2 < (rows)) (y)[(long)((m_base) + 2) * (n) + (col)] = f2bf(_v.s2);         \
      if ((m_base) + 3 < (rows)) (y)[(long)((m_base) + 3) * (n) + (col)] = f2bf(_v.s3);         \
      if ((m_base) + 4 < (rows)) (y)[(long)((m_base) + 4) * (n) + (col)] = f2bf(_v.s4);         \
      if ((m_base) + 5 < (rows)) (y)[(long)((m_base) + 5) * (n) + (col)] = f2bf(_v.s5);         \
      if ((m_base) + 6 < (rows)) (y)[(long)((m_base) + 6) * (n) + (col)] = f2bf(_v.s6);         \
      if ((m_base) + 7 < (rows)) (y)[(long)((m_base) + 7) * (n) + (col)] = f2bf(_v.s7);         \
    }                                                                                           \
  } while (0)

static inline int8 unpack16_i8_to_bf16_vnni(uint4 wv) {
  const float8 fa = convert_float8(as_char8((uint2)(wv.x, wv.y)));
  const float8 fb = convert_float8(as_char8((uint2)(wv.z, wv.w)));
  uint8 r;
  r.s0 = (uint)f2bf(fa.s0) | ((uint)f2bf(fa.s1) << 16);
  r.s1 = (uint)f2bf(fa.s2) | ((uint)f2bf(fa.s3) << 16);
  r.s2 = (uint)f2bf(fa.s4) | ((uint)f2bf(fa.s5) << 16);
  r.s3 = (uint)f2bf(fa.s6) | ((uint)f2bf(fa.s7) << 16);
  r.s4 = (uint)f2bf(fb.s0) | ((uint)f2bf(fb.s1) << 16);
  r.s5 = (uint)f2bf(fb.s2) | ((uint)f2bf(fb.s3) << 16);
  r.s6 = (uint)f2bf(fb.s4) | ((uint)f2bf(fb.s5) << 16);
  r.s7 = (uint)f2bf(fb.s6) | ((uint)f2bf(fb.s7) << 16);
  return as_int8(r);
}

static inline int8 unpack16_e4m3_to_bf16_vnni(uint4 wv) {
  uint8 r;
  r.s0 = e4m3_to_bf16(wv.x & 0xffu) | (e4m3_to_bf16((wv.x >> 8) & 0xffu) << 16);
  r.s1 = e4m3_to_bf16((wv.x >> 16) & 0xffu) | (e4m3_to_bf16(wv.x >> 24) << 16);
  r.s2 = e4m3_to_bf16(wv.y & 0xffu) | (e4m3_to_bf16((wv.y >> 8) & 0xffu) << 16);
  r.s3 = e4m3_to_bf16((wv.y >> 16) & 0xffu) | (e4m3_to_bf16(wv.y >> 24) << 16);
  r.s4 = e4m3_to_bf16(wv.z & 0xffu) | (e4m3_to_bf16((wv.z >> 8) & 0xffu) << 16);
  r.s5 = e4m3_to_bf16((wv.z >> 16) & 0xffu) | (e4m3_to_bf16(wv.z >> 24) << 16);
  r.s6 = e4m3_to_bf16(wv.w & 0xffu) | (e4m3_to_bf16((wv.w >> 8) & 0xffu) << 16);
  r.s7 = e4m3_to_bf16((wv.w >> 16) & 0xffu) | (e4m3_to_bf16(wv.w >> 24) << 16);
  return as_int8(r);
}

static inline int8 unpack16_fp4_to_bf16_vnni(uint2 w2) {
  uint8 r;
  r.s0 = fp4_pair_to_bf16(w2.x & 0xffu);
  r.s1 = fp4_pair_to_bf16((w2.x >> 8) & 0xffu);
  r.s2 = fp4_pair_to_bf16((w2.x >> 16) & 0xffu);
  r.s3 = fp4_pair_to_bf16(w2.x >> 24);
  r.s4 = fp4_pair_to_bf16(w2.y & 0xffu);
  r.s5 = fp4_pair_to_bf16((w2.y >> 8) & 0xffu);
  r.s6 = fp4_pair_to_bf16((w2.y >> 16) & 0xffu);
  r.s7 = fp4_pair_to_bf16(w2.y >> 24);
  return as_int8(r);
}

Q4_SG16 Q4_WG(128) __kernel void q4_xmx_gemm_bf16(__global const ushort* x, __global const ushort* w,
                                                  __global ushort* y, int rows, int n, int k) {
  __local ushort sA[32][32];
  const int tid = (int)get_local_id(0);
  const int sg = (int)get_sub_group_id(), lane = (int)get_sub_group_local_id();
  const int sg_m = sg >> 2, sg_n = sg & 3;
  const int m0 = (int)get_group_id(1) * 32;
  const int col = (int)get_group_id(0) * 64 + sg_n * 16 + lane;
  const int col_s = min(col, n - 1);
  __global const uint* wu = (__global const uint*)(w + (long)col_s * k);
  float8 c0 = (float8)(0.0f), c1 = (float8)(0.0f);
  for (int k0 = 0; k0 < k; k0 += 32) {
    XMX_LOAD_A32(sA, x, m0, k0, rows, k, tid);
    BARRIER();
    short8 a00, a10, a01, a11;
    XMX_PACK_A(sA, sg_m * 16, 0, lane, a00);
    XMX_PACK_A(sA, sg_m * 16 + 8, 0, lane, a10);
    XMX_PACK_A(sA, sg_m * 16, 16, lane, a01);
    XMX_PACK_A(sA, sg_m * 16 + 8, 16, lane, a11);
    const int8 b0 = as_int8(vload8(0, wu + (k0 >> 1)));
    const int8 b1 = as_int8(vload8(0, wu + (k0 >> 1) + 8));
    c0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a00, b0, c0);
    c1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a10, b0, c1);
    c0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a01, b1, c0);
    c1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a11, b1, c1);
    BARRIER();
  }
  const int mb = m0 + sg_m * 16;
  XMX_STORE_C8(y, mb, col, rows, n, c0, 1.0f);
  XMX_STORE_C8(y, mb + 8, col, rows, n, c1, 1.0f);
}

Q4_SG16 Q4_WG(128) __kernel void q4_xmx_gemm_w8a16(__global const ushort* x, __global const uchar* w,
                                                   __global const float* row_scale, __global ushort* y,
                                                   int rows, int n, int k) {
  __local ushort sA[32][32];
  const int tid = (int)get_local_id(0);
  const int sg = (int)get_sub_group_id(), lane = (int)get_sub_group_local_id();
  const int sg_m = sg >> 2, sg_n = sg & 3;
  const int m0 = (int)get_group_id(1) * 32;
  const int col = (int)get_group_id(0) * 64 + sg_n * 16 + lane;
  const int col_s = min(col, n - 1);
  __global const uint* wu = (__global const uint*)(w + (long)col_s * k);
  float8 c0 = (float8)(0.0f), c1 = (float8)(0.0f);
  for (int k0 = 0; k0 < k; k0 += 32) {
    XMX_LOAD_A32(sA, x, m0, k0, rows, k, tid);
    BARRIER();
    short8 a00, a10, a01, a11;
    XMX_PACK_A(sA, sg_m * 16, 0, lane, a00);
    XMX_PACK_A(sA, sg_m * 16 + 8, 0, lane, a10);
    XMX_PACK_A(sA, sg_m * 16, 16, lane, a01);
    XMX_PACK_A(sA, sg_m * 16 + 8, 16, lane, a11);
    const int8 b0 = unpack16_i8_to_bf16_vnni(vload4(0, wu + (k0 >> 2)));
    const int8 b1 = unpack16_i8_to_bf16_vnni(vload4(0, wu + (k0 >> 2) + 4));
    c0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a00, b0, c0);
    c1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a10, b0, c1);
    c0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a01, b1, c0);
    c1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a11, b1, c1);
    BARRIER();
  }
  const float rs = row_scale[col_s];
  const int mb = m0 + sg_m * 16;
  XMX_STORE_C8(y, mb, col, rows, n, c0, rs);
  XMX_STORE_C8(y, mb + 8, col, rows, n, c1, rs);
}

Q4_SG16 Q4_WG(128) __kernel void q4_xmx_gemm_mxfp8(__global const ushort* x, __global const uchar* w,
                                                   __global const uchar* scale, __global ushort* y,
                                                   int rows, int n, int k) {
  __local ushort sA[32][32];
  const int tid = (int)get_local_id(0);
  const int sg = (int)get_sub_group_id(), lane = (int)get_sub_group_local_id();
  const int sg_m = sg >> 2, sg_n = sg & 3;
  const int m0 = (int)get_group_id(1) * 32;
  const int col = (int)get_group_id(0) * 64 + sg_n * 16 + lane;
  const int col_s = min(col, n - 1);
  __global const uint* wu = (__global const uint*)(w + (long)col_s * k);
  __global const uchar* sr = scale + (long)col_s * (k >> 5);
  float8 c0 = (float8)(0.0f), c1 = (float8)(0.0f);
  for (int k0 = 0; k0 < k; k0 += 32) {
    XMX_LOAD_A32(sA, x, m0, k0, rows, k, tid);
    BARRIER();
    short8 a00, a10, a01, a11;
    XMX_PACK_A(sA, sg_m * 16, 0, lane, a00);
    XMX_PACK_A(sA, sg_m * 16 + 8, 0, lane, a10);
    XMX_PACK_A(sA, sg_m * 16, 16, lane, a01);
    XMX_PACK_A(sA, sg_m * 16 + 8, 16, lane, a11);
    const int8 b0 = unpack16_e4m3_to_bf16_vnni(vload4(0, wu + (k0 >> 2)));
    const int8 b1 = unpack16_e4m3_to_bf16_vnni(vload4(0, wu + (k0 >> 2) + 4));
    float8 t0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a00, b0, (float8)(0.0f));
    float8 t1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a10, b0, (float8)(0.0f));
    t0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a01, b1, t0);
    t1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a11, b1, t1);
    const float sc = ue8m0_to_f(sr[k0 >> 5]);
    c0 = fma(t0, sc, c0);
    c1 = fma(t1, sc, c1);
    BARRIER();
  }
  const int mb = m0 + sg_m * 16;
  XMX_STORE_C8(y, mb, col, rows, n, c0, 1.0f);
  XMX_STORE_C8(y, mb + 8, col, rows, n, c1, 1.0f);
}

Q4_SG16 Q4_WG(128) __kernel void q4_xmx_gemm_nvfp4(__global const ushort* x, __global const uchar* w,
                                                   __global const uchar* scale, float global_scale,
                                                   __global ushort* y, int rows, int n, int k) {
  __local ushort sA[32][32];
  const int tid = (int)get_local_id(0);
  const int sg = (int)get_sub_group_id(), lane = (int)get_sub_group_local_id();
  const int sg_m = sg >> 2, sg_n = sg & 3;
  const int m0 = (int)get_group_id(1) * 32;
  const int col = (int)get_group_id(0) * 64 + sg_n * 16 + lane;
  const int col_s = min(col, n - 1);
  __global const uint* wu = (__global const uint*)(w + (long)col_s * (k >> 1));
  __global const uchar* sr = scale + (long)col_s * (k >> 4);
  float8 c0 = (float8)(0.0f), c1 = (float8)(0.0f);
  for (int k0 = 0; k0 < k; k0 += 32) {
    XMX_LOAD_A32(sA, x, m0, k0, rows, k, tid);
    BARRIER();
    short8 a00, a10, a01, a11;
    XMX_PACK_A(sA, sg_m * 16, 0, lane, a00);
    XMX_PACK_A(sA, sg_m * 16 + 8, 0, lane, a10);
    XMX_PACK_A(sA, sg_m * 16, 16, lane, a01);
    XMX_PACK_A(sA, sg_m * 16 + 8, 16, lane, a11);
    const int8 b0 = unpack16_fp4_to_bf16_vnni(vload2(0, wu + (k0 >> 3)));
    const int8 b1 = unpack16_fp4_to_bf16_vnni(vload2(0, wu + (k0 >> 3) + 2));
    const float sc0 = e4m3_to_f(sr[k0 >> 4]);
    const float sc1 = e4m3_to_f(sr[(k0 >> 4) + 1]);
    c0 = fma(intel_sub_group_bf16_bf16_matrix_mad_k16(a00, b0, (float8)(0.0f)), sc0, c0);
    c1 = fma(intel_sub_group_bf16_bf16_matrix_mad_k16(a10, b0, (float8)(0.0f)), sc0, c1);
    c0 = fma(intel_sub_group_bf16_bf16_matrix_mad_k16(a01, b1, (float8)(0.0f)), sc1, c0);
    c1 = fma(intel_sub_group_bf16_bf16_matrix_mad_k16(a11, b1, (float8)(0.0f)), sc1, c1);
    BARRIER();
  }
  const int mb = m0 + sg_m * 16;
  XMX_STORE_C8(y, mb, col, rows, n, c0, global_scale);
  XMX_STORE_C8(y, mb + 8, col, rows, n, c1, global_scale);
}

// --- Spec/Verify BM=8 x BN=128 x BK=64 100%-Coalesced XMX DPAS (rows <= 8, k % 64 == 0) ---------
// Grid: D1(ceil_div(n, 128)), Local: D1(128).  1(M) x 8(N) SGs: zero wasted M-padding!
Q4_SG16 Q4_WG(128) __kernel void q4_xmx_r8_bf16(__global const ushort* x, __global const ushort* w,
                                                __global ushort* y, int rows, int n, int k) {
  __local ushort sA[8][64];
  __local uint sB[128][33];
  const int tid = (int)get_local_id(0);
  const int sg = (int)get_sub_group_id(), lane = (int)get_sub_group_local_id();
  const int n0 = (int)get_group_id(0) * 128;
  const int loc_n = sg * 16 + lane;
  const int col = n0 + loc_n;
  __global const uint* wu = (__global const uint*)w;
  const long k_u32 = (long)(k >> 1);
  float8 c0 = (float8)(0.0f);
  for (int k0 = 0; k0 < k; k0 += 64) {
    XMX_LOAD_A8x64(sA, x, k0, rows, k, tid);
#pragma unroll
    for (int p = 0; p < 8; ++p) {
      const int idx = tid + p * 128;
      const int bn = idx >> 3;
      const int bk = (idx & 7) * 4;
      const int gn = min(n0 + bn, n - 1);
      const uint4 v = vload4(0, wu + (long)gn * k_u32 + (k0 >> 1) + bk);
      sB[bn][bk + 0] = v.x; sB[bn][bk + 1] = v.y; sB[bn][bk + 2] = v.z; sB[bn][bk + 3] = v.w;
    }
    BARRIER();
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      short8 a0;
      XMX_PACK_A(sA, 0, kk * 16, lane, a0);
      const int8 b = (int8)((int)sB[loc_n][kk * 8 + 0], (int)sB[loc_n][kk * 8 + 1],
                            (int)sB[loc_n][kk * 8 + 2], (int)sB[loc_n][kk * 8 + 3],
                            (int)sB[loc_n][kk * 8 + 4], (int)sB[loc_n][kk * 8 + 5],
                            (int)sB[loc_n][kk * 8 + 6], (int)sB[loc_n][kk * 8 + 7]);
      c0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, b, c0);
    }
    BARRIER();
  }
  XMX_STORE_C8(y, 0, col, rows, n, c0, 1.0f);
}

Q4_SG16 Q4_WG(128) __kernel void q4_xmx_r8_w8a16(__global const ushort* x, __global const uchar* w,
                                                 __global const float* row_scale, __global ushort* y,
                                                 int rows, int n, int k) {
  __local ushort sA[8][64];
  __local uint sB[128][17];
  const int tid = (int)get_local_id(0);
  const int sg = (int)get_sub_group_id(), lane = (int)get_sub_group_local_id();
  const int n0 = (int)get_group_id(0) * 128;
  const int loc_n = sg * 16 + lane;
  const int col = n0 + loc_n;
  const int col_s = min(col, n - 1);
  __global const uint* wu = (__global const uint*)w;
  const long k_u32 = (long)(k >> 2);
  float8 c0 = (float8)(0.0f);
  for (int k0 = 0; k0 < k; k0 += 64) {
    XMX_LOAD_A8x64(sA, x, k0, rows, k, tid);
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const int idx = tid + p * 128;
      const int bn = idx >> 2;
      const int bk = (idx & 3) * 4;
      const int gn = min(n0 + bn, n - 1);
      const uint4 v = vload4(0, wu + (long)gn * k_u32 + (k0 >> 2) + bk);
      sB[bn][bk + 0] = v.x; sB[bn][bk + 1] = v.y; sB[bn][bk + 2] = v.z; sB[bn][bk + 3] = v.w;
    }
    BARRIER();
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      short8 a0;
      XMX_PACK_A(sA, 0, kk * 16, lane, a0);
      const uint4 wv = (uint4)(sB[loc_n][kk * 4 + 0], sB[loc_n][kk * 4 + 1],
                               sB[loc_n][kk * 4 + 2], sB[loc_n][kk * 4 + 3]);
      c0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, unpack16_i8_to_bf16_vnni(wv), c0);
    }
    BARRIER();
  }
  XMX_STORE_C8(y, 0, col, rows, n, c0, row_scale[col_s]);
}

Q4_SG16 Q4_WG(128) __kernel void q4_xmx_r8_mxfp8(__global const ushort* x, __global const uchar* w,
                                                 __global const uchar* scale, __global ushort* y,
                                                 int rows, int n, int k) {
  __local ushort sA[8][64];
  __local uint sB[128][17];
  __local uchar sS[128][2];
  const int tid = (int)get_local_id(0);
  const int sg = (int)get_sub_group_id(), lane = (int)get_sub_group_local_id();
  const int n0 = (int)get_group_id(0) * 128;
  const int loc_n = sg * 16 + lane;
  const int col = n0 + loc_n;
  __global const uint* wu = (__global const uint*)w;
  const long k_u32 = (long)(k >> 2);
  const long k_sc = (long)(k >> 5);
  float8 c0 = (float8)(0.0f);
  for (int k0 = 0; k0 < k; k0 += 64) {
    XMX_LOAD_A8x64(sA, x, k0, rows, k, tid);
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const int idx = tid + p * 128;
      const int bn = idx >> 2;
      const int bk = (idx & 3) * 4;
      const int gn = min(n0 + bn, n - 1);
      const uint4 v = vload4(0, wu + (long)gn * k_u32 + (k0 >> 2) + bk);
      sB[bn][bk + 0] = v.x; sB[bn][bk + 1] = v.y; sB[bn][bk + 2] = v.z; sB[bn][bk + 3] = v.w;
    }
    {
      const int gn = min(n0 + tid, n - 1);
      sS[tid][0] = scale[(long)gn * k_sc + (k0 >> 5)];
      sS[tid][1] = scale[(long)gn * k_sc + (k0 >> 5) + 1];
    }
    BARRIER();
#pragma unroll
    for (int blk = 0; blk < 2; ++blk) {
      short8 a0, a1;
      XMX_PACK_A(sA, 0, blk * 32, lane, a0);
      XMX_PACK_A(sA, 0, blk * 32 + 16, lane, a1);
      const uint4 wv0 = (uint4)(sB[loc_n][blk * 8 + 0], sB[loc_n][blk * 8 + 1],
                                sB[loc_n][blk * 8 + 2], sB[loc_n][blk * 8 + 3]);
      const uint4 wv1 = (uint4)(sB[loc_n][blk * 8 + 4], sB[loc_n][blk * 8 + 5],
                                sB[loc_n][blk * 8 + 6], sB[loc_n][blk * 8 + 7]);
      float8 t0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, unpack16_e4m3_to_bf16_vnni(wv0), (float8)(0.0f));
      t0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, unpack16_e4m3_to_bf16_vnni(wv1), t0);
      c0 = fma(t0, ue8m0_to_f(sS[loc_n][blk]), c0);
    }
    BARRIER();
  }
  XMX_STORE_C8(y, 0, col, rows, n, c0, 1.0f);
}

Q4_SG16 Q4_WG(128) __kernel void q4_xmx_r8_nvfp4(__global const ushort* x, __global const uchar* w,
                                                 __global const uchar* scale, float global_scale,
                                                 __global ushort* y, int rows, int n, int k) {
  __local ushort sA[8][64];
  __local uint sB[128][9];
  __local uchar sS[128][4];
  const int tid = (int)get_local_id(0);
  const int sg = (int)get_sub_group_id(), lane = (int)get_sub_group_local_id();
  const int n0 = (int)get_group_id(0) * 128;
  const int loc_n = sg * 16 + lane;
  const int col = n0 + loc_n;
  __global const uint* wu = (__global const uint*)w;
  const long k_u32 = (long)(k >> 3);
  const long k_sc = (long)(k >> 4);
  float8 c0 = (float8)(0.0f);
  for (int k0 = 0; k0 < k; k0 += 64) {
    XMX_LOAD_A8x64(sA, x, k0, rows, k, tid);
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int idx = tid + p * 128;
      const int bn = idx >> 1;
      const int bk = (idx & 1) * 4;
      const int gn = min(n0 + bn, n - 1);
      const uint4 v = vload4(0, wu + (long)gn * k_u32 + (k0 >> 3) + bk);
      sB[bn][bk + 0] = v.x; sB[bn][bk + 1] = v.y; sB[bn][bk + 2] = v.z; sB[bn][bk + 3] = v.w;
    }
    {
      const int gn = min(n0 + tid, n - 1);
      const long sb = (long)gn * k_sc + (k0 >> 4);
      sS[tid][0] = scale[sb + 0]; sS[tid][1] = scale[sb + 1];
      sS[tid][2] = scale[sb + 2]; sS[tid][3] = scale[sb + 3];
    }
    BARRIER();
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      short8 a0;
      XMX_PACK_A(sA, 0, kk * 16, lane, a0);
      const int8 b = unpack16_fp4_to_bf16_vnni((uint2)(sB[loc_n][kk * 2 + 0], sB[loc_n][kk * 2 + 1]));
      c0 = fma(intel_sub_group_bf16_bf16_matrix_mad_k16(a0, b, (float8)(0.0f)), e4m3_to_f(sS[loc_n][kk]), c0);
    }
    BARRIER();
  }
  XMX_STORE_C8(y, 0, col, rows, n, c0, global_scale);
}

// ================================================================================================
// Phase 2B: GPU-driven Unique-Expert Grouped NVFP4 MoE with Battlemage Xe2 XMX DPAS
//   q4_moe_group_build: 1 WG (256 threads) sorts slots [0..total_slots) by expert [0..E) and builds
//   BM=8 tiles (tile_exp, tile_off, tile_len), writing total tile count to d_num_tiles[0].
//   Zero host sync!
// ================================================================================================
Q4_SG16 Q4_WG(256) __kernel void q4_moe_group_build(
    __global const int* picks, int total_slots, int E, __global int* sorted_slots,
    __global int* tile_exp, __global int* tile_off, __global int* tile_len, __global int* d_num_tiles) {
  __local uint cnt[256];
  __local uint off[256];
  __local uint cur[256];
  __local uint tile_base[256];
  const int t = (int)get_local_id(0);
  cnt[t] = 0u;
  BARRIER();
  for (int s = t; s < total_slots; s += 256) {
    const int e = picks[s];
    if (e >= 0 && e < E) atomic_add((volatile __local uint*)&cnt[e], 1u);
  }
  BARRIER();
  // Serial prefix sum in lane 0 (256 items = <1 us)
  if (t == 0) {
    uint sum = 0u, tsum = 0u;
    for (int e = 0; e < 256; ++e) {
      const uint c = (e < E) ? cnt[e] : 0u;
      off[e] = sum;
      cur[e] = sum;
      sum += c;
      tile_base[e] = tsum;
      tsum += (c + 7u) >> 3;  // BM = 8 tiles per expert
    }
    d_num_tiles[0] = (int)tsum;
  }
  BARRIER();
  for (int s = t; s < total_slots; s += 256) {
    const int e = picks[s];
    if (e >= 0 && e < E) {
      const uint pos = atomic_add((volatile __local uint*)&cur[e], 1u);
      sorted_slots[pos] = s;
    }
  }
  BARRIER();
  if (t < E) {
    const uint c = cnt[t];
    const uint o = off[t];
    const uint tb = tile_base[t];
    const uint nt = (c + 7u) >> 3;
    for (uint ti = 0; ti < nt; ++ti) {
      const uint start = ti * 8u;
      const uint len = min(8u, c - start);
      tile_exp[tb + ti] = t;
      tile_off[tb + ti] = (int)(o + start);
      tile_len[tb + ti] = (int)len;
    }
  }
}

// Low-register streaming NVFP4 dot (peak 8 float regs instead of 32 — prevents register spilling in multi-row MoE)
static inline float nvfp4_chunk_dot_lr(uint4 wv, uint s0, uint s1, __global const ushort* xp, float acc) {
  float p0 = 0.0f;
  {
    const float8 x0 = ld8(xp);
    p0 = fma(x0.s0, fp4_to_f(wv.x & 15u), p0);         p0 = fma(x0.s1, fp4_to_f((wv.x >> 4) & 15u), p0);
    p0 = fma(x0.s2, fp4_to_f((wv.x >> 8) & 15u), p0);  p0 = fma(x0.s3, fp4_to_f((wv.x >> 12) & 15u), p0);
    p0 = fma(x0.s4, fp4_to_f((wv.x >> 16) & 15u), p0); p0 = fma(x0.s5, fp4_to_f((wv.x >> 20) & 15u), p0);
    p0 = fma(x0.s6, fp4_to_f((wv.x >> 24) & 15u), p0); p0 = fma(x0.s7, fp4_to_f(wv.x >> 28), p0);
  }
  {
    const float8 x1 = ld8(xp + 8);
    p0 = fma(x1.s0, fp4_to_f(wv.y & 15u), p0);         p0 = fma(x1.s1, fp4_to_f((wv.y >> 4) & 15u), p0);
    p0 = fma(x1.s2, fp4_to_f((wv.y >> 8) & 15u), p0);  p0 = fma(x1.s3, fp4_to_f((wv.y >> 12) & 15u), p0);
    p0 = fma(x1.s4, fp4_to_f((wv.y >> 16) & 15u), p0); p0 = fma(x1.s5, fp4_to_f((wv.y >> 20) & 15u), p0);
    p0 = fma(x1.s6, fp4_to_f((wv.y >> 24) & 15u), p0); p0 = fma(x1.s7, fp4_to_f(wv.y >> 28), p0);
  }
  acc = fma(p0, e4m3_to_f(s0), acc);
  float p1 = 0.0f;
  {
    const float8 x2 = ld8(xp + 16);
    p1 = fma(x2.s0, fp4_to_f(wv.z & 15u), p1);         p1 = fma(x2.s1, fp4_to_f((wv.z >> 4) & 15u), p1);
    p1 = fma(x2.s2, fp4_to_f((wv.z >> 8) & 15u), p1);  p1 = fma(x2.s3, fp4_to_f((wv.z >> 12) & 15u), p1);
    p1 = fma(x2.s4, fp4_to_f((wv.z >> 16) & 15u), p1); p1 = fma(x2.s5, fp4_to_f((wv.z >> 20) & 15u), p1);
    p1 = fma(x2.s6, fp4_to_f((wv.z >> 24) & 15u), p1); p1 = fma(x2.s7, fp4_to_f(wv.z >> 28), p1);
  }
  {
    const float8 x3 = ld8(xp + 24);
    p1 = fma(x3.s0, fp4_to_f(wv.w & 15u), p1);         p1 = fma(x3.s1, fp4_to_f((wv.w >> 4) & 15u), p1);
    p1 = fma(x3.s2, fp4_to_f((wv.w >> 8) & 15u), p1);  p1 = fma(x3.s3, fp4_to_f((wv.w >> 12) & 15u), p1);
    p1 = fma(x3.s4, fp4_to_f((wv.w >> 16) & 15u), p1); p1 = fma(x3.s5, fp4_to_f((wv.w >> 20) & 15u), p1);
    p1 = fma(x3.s6, fp4_to_f((wv.w >> 24) & 15u), p1); p1 = fma(x3.s7, fp4_to_f(wv.w >> 28), p1);
  }
  return fma(p1, e4m3_to_f(s1), acc);
}

// Coalesced Grouped NVFP4 Gate+Up+SiLU (2 cols/SG on tlen==1 fast path, 0 B register spill!)
// Grid: D2(ceil_div(inter, 16), max_tiles), Local: D1(128).
Q4_SG16 Q4_WG(128) __kernel void q4_moe_grouped_gemv_gate_up(
    __global const ushort* x, __global const int* sorted_slots, __global const int* tile_exp,
    __global const int* tile_off, __global const int* tile_len, __global const int* d_num_tiles,
    __global const uchar* __global const* gate_w, __global const uchar* __global const* gate_s,
    __global const float* gate_gs, __global const uchar* __global const* up_w,
    __global const uchar* __global const* up_s, __global const float* up_gs,
    __global ushort* hbuf, int top_k, int hidden, int inter) {
  const int tile = (int)get_group_id(1);
  if (tile >= d_num_tiles[0]) return;
  __local int s_slots[8], s_rows[8];
  const int tid = (int)get_local_id(0);
  const int e = tile_exp[tile];
  const int toff = tile_off[tile];
  const int tlen = tile_len[tile];
  if (tid < tlen) {
    const int s = sorted_slots[toff + tid];
    s_slots[tid] = s;
    s_rows[tid] = s / top_k;
  }
  BARRIER();
  const int base_col = (int)get_group_id(0) * 16 + (int)get_sub_group_id() * 2;
  if (base_col >= inter) return;
  const int has1 = (base_col + 1 < inter);
  const int lane = (int)get_sub_group_local_id();
  const long wrow = hidden >> 1, srow = hidden >> 4;
  const float ggs = gate_gs[e], ugs = up_gs[e];
  const int nch = hidden >> 5;
  if (tlen == 1) {
    __global const uint* gw0 = (__global const uint*)(gate_w[e] + (long)base_col * wrow);
    __global const uint* gw1 = has1 ? (__global const uint*)(gate_w[e] + (long)(base_col + 1) * wrow) : gw0;
    __global const uint* uw0 = (__global const uint*)(up_w[e] + (long)base_col * wrow);
    __global const uint* uw1 = has1 ? (__global const uint*)(up_w[e] + (long)(base_col + 1) * wrow) : uw0;
    __global const uchar* gsr0 = gate_s[e] + (long)base_col * srow;
    __global const uchar* gsr1 = has1 ? (gate_s[e] + (long)(base_col + 1) * srow) : gsr0;
    __global const uchar* usr0 = up_s[e] + (long)base_col * srow;
    __global const uchar* usr1 = has1 ? (up_s[e] + (long)(base_col + 1) * srow) : usr0;
    __global const ushort* x0 = x + (long)s_rows[0] * hidden;
    float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
    for (int c = lane; c < nch; c += SG) {
      __global const ushort* xp = x0 + c * 32;
      const float8 v0 = ld8(xp), v1 = ld8(xp + 8), v2 = ld8(xp + 16), v3 = ld8(xp + 24);
      const uint4 wgv0 = vload4(c, gw0);
      ag0 = fma(fp4w_dot(wgv0.w, v3, fp4w_dot(wgv0.z, v2, 0.0f)), e4m3_to_f(gsr0[2 * c + 1]),
                fma(fp4w_dot(wgv0.y, v1, fp4w_dot(wgv0.x, v0, 0.0f)), e4m3_to_f(gsr0[2 * c]), ag0));
      const uint4 wuv0 = vload4(c, uw0);
      au0 = fma(fp4w_dot(wuv0.w, v3, fp4w_dot(wuv0.z, v2, 0.0f)), e4m3_to_f(usr0[2 * c + 1]),
                fma(fp4w_dot(wuv0.y, v1, fp4w_dot(wuv0.x, v0, 0.0f)), e4m3_to_f(usr0[2 * c]), au0));
      if (has1) {
        const uint4 wgv1 = vload4(c, gw1);
        ag1 = fma(fp4w_dot(wgv1.w, v3, fp4w_dot(wgv1.z, v2, 0.0f)), e4m3_to_f(gsr1[2 * c + 1]),
                  fma(fp4w_dot(wgv1.y, v1, fp4w_dot(wgv1.x, v0, 0.0f)), e4m3_to_f(gsr1[2 * c]), ag1));
        const uint4 wuv1 = vload4(c, uw1);
        au1 = fma(fp4w_dot(wuv1.w, v3, fp4w_dot(wuv1.z, v2, 0.0f)), e4m3_to_f(usr1[2 * c + 1]),
                  fma(fp4w_dot(wuv1.y, v1, fp4w_dot(wuv1.x, v0, 0.0f)), e4m3_to_f(usr1[2 * c]), au1));
      }
    }
    const float gv0 = sub_group_reduce_add(ag0) * ggs;
    const float uv0 = sub_group_reduce_add(au0) * ugs;
    if (lane == 0) hbuf[(long)s_slots[0] * inter + base_col] = f2bf(hc_silu(gv0) * uv0);
    if (has1) {
      const float gv1 = sub_group_reduce_add(ag1) * ggs;
      const float uv1 = sub_group_reduce_add(au1) * ugs;
      if (lane == 0) hbuf[(long)s_slots[0] * inter + base_col + 1] = f2bf(hc_silu(gv1) * uv1);
    }
    return;
  }
  for (int cc = 0; cc < 2; ++cc) {
    const int col = base_col + cc;
    if (col >= inter) break;
    __global const uint* gw = (__global const uint*)(gate_w[e] + (long)col * wrow);
    __global const uint* uw = (__global const uint*)(up_w[e] + (long)col * wrow);
    __global const uchar* gsr = gate_s[e] + (long)col * srow;
    __global const uchar* usr = up_s[e] + (long)col * srow;
    for (int m0 = 0; m0 < tlen; m0 += 2) {
      const int mhas1 = (m0 + 1 < tlen);
      __global const ushort* x0 = x + (long)s_rows[m0] * hidden;
      __global const ushort* x1 = mhas1 ? (x + (long)s_rows[m0 + 1] * hidden) : x0;
      float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
      for (int c = lane; c < nch; c += SG) {
        const uint4 wgv = vload4(c, gw);
        const uint gs0 = gsr[2 * c], gs1 = gsr[2 * c + 1];
        ag0 = nvfp4_chunk_dot_lr(wgv, gs0, gs1, x0 + c * 32, ag0);
        if (mhas1) ag1 = nvfp4_chunk_dot_lr(wgv, gs0, gs1, x1 + c * 32, ag1);
        const uint4 wuv = vload4(c, uw);
        const uint us0 = usr[2 * c], us1 = usr[2 * c + 1];
        au0 = nvfp4_chunk_dot_lr(wuv, us0, us1, x0 + c * 32, au0);
        if (mhas1) au1 = nvfp4_chunk_dot_lr(wuv, us0, us1, x1 + c * 32, au1);
      }
      const float gv0 = sub_group_reduce_add(ag0) * ggs;
      const float uv0 = sub_group_reduce_add(au0) * ugs;
      if (lane == 0) hbuf[(long)s_slots[m0] * inter + col] = f2bf(hc_silu(gv0) * uv0);
      if (mhas1) {
        const float gv1 = sub_group_reduce_add(ag1) * ggs;
        const float uv1 = sub_group_reduce_add(au1) * ugs;
        if (lane == 0) hbuf[(long)s_slots[m0 + 1] * inter + col] = f2bf(hc_silu(gv1) * uv1);
      }
    }
  }
}

// Coalesced Grouped NVFP4 Down (4 cols/SG on tlen==1 fast path, 0 B register spill!)
// Grid: D2(ceil_div(hidden, 32), max_tiles), Local: D1(128).
Q4_SG16 Q4_WG(128) __kernel void q4_moe_grouped_gemv_down(
    __global const ushort* hbuf, __global const int* sorted_slots, __global const int* tile_exp,
    __global const int* tile_off, __global const int* tile_len, __global const int* d_num_tiles,
    __global const uchar* __global const* down_w, __global const uchar* __global const* down_s,
    __global const float* down_gs, __global ushort* eout, int hidden, int inter) {
  const int tile = (int)get_group_id(1);
  if (tile >= d_num_tiles[0]) return;
  __local int s_slots[8];
  const int tid = (int)get_local_id(0);
  const int e = tile_exp[tile];
  const int toff = tile_off[tile];
  const int tlen = tile_len[tile];
  if (tid < tlen) s_slots[tid] = sorted_slots[toff + tid];
  BARRIER();
  const int base_col = (int)get_group_id(0) * 32 + (int)get_sub_group_id() * 4;
  if (base_col >= hidden) return;
  const int lane = (int)get_sub_group_local_id();
  const long wrow = inter >> 1, srow = inter >> 4;
  __global const uchar* wb = down_w[e];
  __global const uchar* sb = down_s[e];
  const float dgs = down_gs[e];
  const int nch = inter >> 5;
  if (tlen == 1) {
    const int c0 = base_col, c1 = min(base_col + 1, hidden - 1), c2 = min(base_col + 2, hidden - 1),
              c3 = min(base_col + 3, hidden - 1);
    __global const uint* dw0 = (__global const uint*)(wb + (long)c0 * wrow);
    __global const uint* dw1 = (__global const uint*)(wb + (long)c1 * wrow);
    __global const uint* dw2 = (__global const uint*)(wb + (long)c2 * wrow);
    __global const uint* dw3 = (__global const uint*)(wb + (long)c3 * wrow);
    __global const uchar* ds0 = sb + (long)c0 * srow;
    __global const uchar* ds1 = sb + (long)c1 * srow;
    __global const uchar* ds2 = sb + (long)c2 * srow;
    __global const uchar* ds3 = sb + (long)c3 * srow;
    __global const ushort* h0 = hbuf + (long)s_slots[0] * inter;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int c = lane; c < nch; c += SG) {
      __global const ushort* hp = h0 + c * 32;
      const float8 x0 = ld8(hp), x1 = ld8(hp + 8), x2 = ld8(hp + 16), x3 = ld8(hp + 24);
      const uint4 v0 = vload4(c, dw0), v1 = vload4(c, dw1), v2 = vload4(c, dw2), v3 = vload4(c, dw3);
      a0 = fma(fp4w_dot(v0.w, x3, fp4w_dot(v0.z, x2, 0.0f)), e4m3_to_f(ds0[2 * c + 1]),
               fma(fp4w_dot(v0.y, x1, fp4w_dot(v0.x, x0, 0.0f)), e4m3_to_f(ds0[2 * c]), a0));
      a1 = fma(fp4w_dot(v1.w, x3, fp4w_dot(v1.z, x2, 0.0f)), e4m3_to_f(ds1[2 * c + 1]),
               fma(fp4w_dot(v1.y, x1, fp4w_dot(v1.x, x0, 0.0f)), e4m3_to_f(ds1[2 * c]), a1));
      a2 = fma(fp4w_dot(v2.w, x3, fp4w_dot(v2.z, x2, 0.0f)), e4m3_to_f(ds2[2 * c + 1]),
               fma(fp4w_dot(v2.y, x1, fp4w_dot(v2.x, x0, 0.0f)), e4m3_to_f(ds2[2 * c]), a2));
      a3 = fma(fp4w_dot(v3.w, x3, fp4w_dot(v3.z, x2, 0.0f)), e4m3_to_f(ds3[2 * c + 1]),
               fma(fp4w_dot(v3.y, x1, fp4w_dot(v3.x, x0, 0.0f)), e4m3_to_f(ds3[2 * c]), a3));
    }
    const float s0 = sub_group_reduce_add(a0) * dgs, s1 = sub_group_reduce_add(a1) * dgs;
    const float s2 = sub_group_reduce_add(a2) * dgs, s3 = sub_group_reduce_add(a3) * dgs;
    if (lane == 0) {
      __global ushort* dst = eout + (long)s_slots[0] * hidden + base_col;
      dst[0] = f2bf(s0);
      if (base_col + 1 < hidden) dst[1] = f2bf(s1);
      if (base_col + 2 < hidden) dst[2] = f2bf(s2);
      if (base_col + 3 < hidden) dst[3] = f2bf(s3);
    }
    return;
  }
  for (int cc = 0; cc < 4; ++cc) {
    const int col = base_col + cc;
    if (col >= hidden) break;
    __global const uint* dw = (__global const uint*)(wb + (long)col * wrow);
    __global const uchar* dsr = sb + (long)col * srow;
    for (int m0 = 0; m0 < tlen; m0 += 4) {
      const int has1 = (m0 + 1 < tlen), has2 = (m0 + 2 < tlen), has3 = (m0 + 3 < tlen);
      __global const ushort* h0 = hbuf + (long)s_slots[m0] * inter;
      __global const ushort* h1 = has1 ? (hbuf + (long)s_slots[m0 + 1] * inter) : h0;
      __global const ushort* h2 = has2 ? (hbuf + (long)s_slots[m0 + 2] * inter) : h0;
      __global const ushort* h3 = has3 ? (hbuf + (long)s_slots[m0 + 3] * inter) : h0;
      float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
      for (int c = lane; c < nch; c += SG) {
        const uint4 wdv = vload4(c, dw);
        const uint ds0 = dsr[2 * c], ds1 = dsr[2 * c + 1];
        a0 = nvfp4_chunk_dot_lr(wdv, ds0, ds1, h0 + c * 32, a0);
        if (has1) a1 = nvfp4_chunk_dot_lr(wdv, ds0, ds1, h1 + c * 32, a1);
        if (has2) a2 = nvfp4_chunk_dot_lr(wdv, ds0, ds1, h2 + c * 32, a2);
        if (has3) a3 = nvfp4_chunk_dot_lr(wdv, ds0, ds1, h3 + c * 32, a3);
      }
      const float d0 = sub_group_reduce_add(a0) * dgs;
      if (lane == 0) eout[(long)s_slots[m0] * hidden + col] = f2bf(d0);
      if (has1) {
        const float d1 = sub_group_reduce_add(a1) * dgs;
        if (lane == 0) eout[(long)s_slots[m0 + 1] * hidden + col] = f2bf(d1);
      }
      if (has2) {
        const float d2 = sub_group_reduce_add(a2) * dgs;
        if (lane == 0) eout[(long)s_slots[m0 + 2] * hidden + col] = f2bf(d2);
      }
      if (has3) {
        const float d3 = sub_group_reduce_add(a3) * dgs;
        if (lane == 0) eout[(long)s_slots[m0 + 3] * hidden + col] = f2bf(d3);
      }
    }
  }
}

// Grouped XMX NVFP4 Gate+Up+SiLU: BM=8, BN=128 (1x8 SGs = 128 items), BK=32.
// Grid: D2(ceil_div(inter, 128), max_tiles), Local: D1(128).
Q4_SG16 Q4_WG(128) __kernel void q4_moe_grouped_nvfp4_gate_up(
    __global const ushort* x, __global const int* sorted_slots, __global const int* tile_exp,
    __global const int* tile_off, __global const int* tile_len, __global const int* d_num_tiles,
    __global const uchar* __global const* gate_w, __global const uchar* __global const* gate_s,
    __global const float* gate_gs, __global const uchar* __global const* up_w,
    __global const uchar* __global const* up_s, __global const float* up_gs,
    __global ushort* hbuf, int top_k, int hidden, int inter) {
  const int tile = (int)get_group_id(1);
  if (tile >= d_num_tiles[0]) return;
  __local ushort sA[8][32];
  __local int s_slots[8];
  const int tid = (int)get_local_id(0);
  const int e = tile_exp[tile];
  const int toff = tile_off[tile];
  const int tlen = tile_len[tile];
  if (tid < 8) s_slots[tid] = (tid < tlen) ? sorted_slots[toff + tid] : -1;
  BARRIER();
  const int sg = (int)get_sub_group_id(), lane = (int)get_sub_group_local_id();
  const int col = (int)get_group_id(0) * 128 + sg * 16 + lane;
  const int col_s = min(col, inter - 1);
  const long wrow = hidden >> 1, srow = hidden >> 4;
  __global const uint* gw = (__global const uint*)(gate_w[e] + (long)col_s * wrow);
  __global const uint* uw = (__global const uint*)(up_w[e] + (long)col_s * wrow);
  __global const uchar* gsr = gate_s[e] + (long)col_s * srow;
  __global const uchar* usr = up_s[e] + (long)col_s * srow;
  float8 cg = (float8)(0.0f), cu = (float8)(0.0f);
  // 128 threads load 8x32 = 256 ushorts (2 ushorts per thread)
  const int am = tid >> 4;         // 0..7
  const int ak = (tid & 15) * 2;   // 0,2,..,30
  const int row_id = (s_slots[am] >= 0) ? (s_slots[am] / top_k) : -1;
  for (int k0 = 0; k0 < hidden; k0 += 32) {
    if (row_id >= 0) {
      const long base = (long)row_id * hidden + k0 + ak;
      sA[am][ak] = x[base];
      sA[am][ak + 1] = x[base + 1];
    } else {
      sA[am][ak] = 0;
      sA[am][ak + 1] = 0;
    }
    BARRIER();
    short8 a0, a1;
    XMX_PACK_A(sA, 0, 0, lane, a0);
    XMX_PACK_A(sA, 0, 16, lane, a1);
    const uint4 wgv = vload4(k0 >> 5, gw);
    const int8 bg0 = unpack16_fp4_to_bf16_vnni((uint2)(wgv.x, wgv.y));
    const int8 bg1 = unpack16_fp4_to_bf16_vnni((uint2)(wgv.z, wgv.w));
    cg = fma(intel_sub_group_bf16_bf16_matrix_mad_k16(a0, bg0, (float8)(0.0f)), e4m3_to_f(gsr[k0 >> 4]), cg);
    cg = fma(intel_sub_group_bf16_bf16_matrix_mad_k16(a1, bg1, (float8)(0.0f)), e4m3_to_f(gsr[(k0 >> 4) + 1]), cg);
    const uint4 wuv = vload4(k0 >> 5, uw);
    const int8 bu0 = unpack16_fp4_to_bf16_vnni((uint2)(wuv.x, wuv.y));
    const int8 bu1 = unpack16_fp4_to_bf16_vnni((uint2)(wuv.z, wuv.w));
    cu = fma(intel_sub_group_bf16_bf16_matrix_mad_k16(a0, bu0, (float8)(0.0f)), e4m3_to_f(usr[k0 >> 4]), cu);
    cu = fma(intel_sub_group_bf16_bf16_matrix_mad_k16(a1, bu1, (float8)(0.0f)), e4m3_to_f(usr[(k0 >> 4) + 1]), cu);
    BARRIER();
  }
  if (col < inter) {
    const float ggs = gate_gs[e], ugs = up_gs[e];
    const float g[8] = {cg.s0, cg.s1, cg.s2, cg.s3, cg.s4, cg.s5, cg.s6, cg.s7};
    const float u[8] = {cu.s0, cu.s1, cu.s2, cu.s3, cu.s4, cu.s5, cu.s6, cu.s7};
    for (int m = 0; m < tlen; ++m) {
      hbuf[(long)s_slots[m] * inter + col] = f2bf(hc_silu(g[m] * ggs) * (u[m] * ugs));
    }
  }
}

// Grouped XMX NVFP4 Down: BM=8, BN=128 (1x8 SGs = 128 items), BK=32.
// Grid: D2(ceil_div(hidden, 128), max_tiles), Local: D1(128).
Q4_SG16 Q4_WG(128) __kernel void q4_moe_grouped_nvfp4_down(
    __global const ushort* hbuf, __global const int* sorted_slots, __global const int* tile_exp,
    __global const int* tile_off, __global const int* tile_len, __global const int* d_num_tiles,
    __global const uchar* __global const* down_w, __global const uchar* __global const* down_s,
    __global const float* down_gs, __global ushort* eout, int hidden, int inter) {
  const int tile = (int)get_group_id(1);
  if (tile >= d_num_tiles[0]) return;
  __local ushort sA[8][32];
  __local int s_slots[8];
  const int tid = (int)get_local_id(0);
  const int e = tile_exp[tile];
  const int toff = tile_off[tile];
  const int tlen = tile_len[tile];
  if (tid < 8) s_slots[tid] = (tid < tlen) ? sorted_slots[toff + tid] : -1;
  BARRIER();
  const int sg = (int)get_sub_group_id(), lane = (int)get_sub_group_local_id();
  const int col = (int)get_group_id(0) * 128 + sg * 16 + lane;
  const int col_s = min(col, hidden - 1);
  __global const uint* dw = (__global const uint*)(down_w[e] + (long)col_s * (inter >> 1));
  __global const uchar* dsr = down_s[e] + (long)col_s * (inter >> 4);
  float8 cd = (float8)(0.0f);
  const int am = tid >> 4;
  const int ak = (tid & 15) * 2;
  const int slot_id = s_slots[am];
  for (int k0 = 0; k0 < inter; k0 += 32) {
    if (slot_id >= 0) {
      const long base = (long)slot_id * inter + k0 + ak;
      sA[am][ak] = hbuf[base];
      sA[am][ak + 1] = hbuf[base + 1];
    } else {
      sA[am][ak] = 0;
      sA[am][ak + 1] = 0;
    }
    BARRIER();
    short8 a0, a1;
    XMX_PACK_A(sA, 0, 0, lane, a0);
    XMX_PACK_A(sA, 0, 16, lane, a1);
    const uint4 wdv = vload4(k0 >> 5, dw);
    const int8 bd0 = unpack16_fp4_to_bf16_vnni((uint2)(wdv.x, wdv.y));
    const int8 bd1 = unpack16_fp4_to_bf16_vnni((uint2)(wdv.z, wdv.w));
    cd = fma(intel_sub_group_bf16_bf16_matrix_mad_k16(a0, bd0, (float8)(0.0f)), e4m3_to_f(dsr[k0 >> 4]), cd);
    cd = fma(intel_sub_group_bf16_bf16_matrix_mad_k16(a1, bd1, (float8)(0.0f)), e4m3_to_f(dsr[(k0 >> 4) + 1]), cd);
    BARRIER();
  }
  if (col < hidden) {
    const float dgs = down_gs[e];
    const float d[8] = {cd.s0, cd.s1, cd.s2, cd.s3, cd.s4, cd.s5, cd.s6, cd.s7};
    for (int m = 0; m < tlen; ++m) {
      eout[(long)s_slots[m] * hidden + col] = f2bf(d[m] * dgs);
    }
  }
}


// ================================================================================================
// Phase 3: Zero-Snapshot Target Verify & Commit + DFlash2 5-Layer Drafter Kernels
// ================================================================================================

// Build 3-gram ids for B candidate rows in d_tokens[0..B-1] from read-only d_hist[2].
__kernel void q4_ple_verify_prep(__global const int* d_tokens, __global const int* d_hist,
                                 __global int* d_ngram, int B, int eos_id) {
  if (get_global_id(0) != 0) return;
  int h0 = d_hist[0], h1 = d_hist[1];
  for (int r = 0; r < B; ++r) {
    const int tok = d_tokens[r];
    d_ngram[r * 3 + 0] = tok;
    d_ngram[r * 3 + 1] = h1;
    d_ngram[r * 3 + 2] = (h1 == eos_id) ? eos_id : h0;
    h0 = h1;
    h1 = tok;
  }
}

// Advance d_hist[2] and ple_tail[nt, w] by *d_acc_cnt accepted tokens.
__kernel void q4_ple_commit_tail(__global const int* d_tokens, __global const ushort* NROW,
                                 __global const int* d_acc_cnt, __global int* d_hist,
                                 __global ushort* TAIL, int w, int nt) {
  const int e = (int)get_global_id(0);
  const int acc = d_acc_cnt[0];
  if (acc <= 0) return;
  if (e == 0) {
    int h0 = d_hist[0], h1 = d_hist[1];
    for (int r = 0; r < acc; ++r) {
      h0 = h1;
      h1 = d_tokens[r];
    }
    d_hist[0] = h0;
    d_hist[1] = h1;
  }
  if (e >= w || nt <= 0) return;
  ushort tmp[16];
  for (int i = 0; i < nt; ++i) {
    const int src = acc + i;
    tmp[i] = src < nt ? TAIL[(long)src * w + e] : NROW[(long)(src - nt) * w + e];
  }
  for (int i = 0; i < nt; ++i) TAIL[(long)i * w + e] = tmp[i];
}

// Read-only GDN verify: identical to q4_gdn_step except `state` is NOT written back!
Q4_SG16 Q4_WG(512) __kernel void q4_gdn_verify(
    __global const ushort* qkv, __global const ushort* zp, __global const ushort* bp, __global const ushort* ap,
    __global const ushort* cs, __global const void* cw, __global const float* a_log, __global const float* dt_bias,
    __global const void* norm_w, float eps, int rows, __global ushort* out, __global const float* state, int NK,
    int NV, int gate_sigmoid, int flags) {
  __local float qs[DK], ks[DK], vs[DV], ys[DV];
  __local float gates[2], rinv_s;
  const int C = 2 * NK * DK + NV * DV;
  const int hv = (int)get_group_id(0), hk = hv / (NV / NK);
  const int t = (int)get_local_id(0), sg = (int)get_sub_group_id(), lane = (int)get_sub_group_local_id();
  int c = -1;
  if (t < DK) c = hk * DK + t;
  else if (t < 2 * DK) c = NK * DK + hk * DK + (t - DK);
  else if (t < 2 * DK + DV) c = 2 * NK * DK + hv * DV + (t - 2 * DK);
  const long sbase = (long)hv * DV * DK;
  float s[4][8];
#pragma unroll
  for (int j = 0; j < 4; ++j)
#pragma unroll
    for (int i = 0; i < 8; ++i) s[j][i] = state[sbase + (long)(sg * 4 + j) * DK + lane * 8 + i];

  for (int r = 0; r < rows; ++r) {
    if (c >= 0) {
      float acc = 0.0f;
#pragma unroll
      for (int tap = 0; tap < TAPS; ++tap) {
        const int at = r + tap;
        const float xv = at < TAPS - 1 ? bf2f(cs[(long)at * C + c]) : bf2f(qkv[(long)(at - (TAPS - 1)) * C + c]);
        const float wv = (flags & 1) ? ((__global const float*)cw)[c * TAPS + tap]
                                     : bf2f(((__global const ushort*)cw)[c * TAPS + tap]);
        acc = acc + wv * xv;
      }
      const float conv = (flags & 8) ? rbf(acc) : acc;
      const float act = rbf(gdn_silu(conv));
      if (t < DK) qs[t] = act;
      else if (t < 2 * DK) ks[t - DK] = act;
      else vs[t - 2 * DK] = act;
    }
    BARRIER();
    if (sg < 2) {
      __local float* xv = sg == 0 ? qs : ks;
      float v8[8], ss = 0.0f;
#pragma unroll
      for (int i = 0; i < 8; ++i) { v8[i] = xv[lane * 8 + i]; ss = ss + v8[i] * v8[i]; }
      ss = sub_group_reduce_add(ss);
      float inv = 1.0f / sqrt(ss + 1e-6f);
      if (sg == 0) inv = inv * (1.0f / sqrt((float)DK));
#pragma unroll
      for (int i = 0; i < 8; ++i) xv[lane * 8 + i] = v8[i] * inv;
    } else if (sg == 2 && lane == 0) {
      const float bv = bf2f(bp[(long)r * NV + hv]);
      const float av = bf2f(ap[(long)r * NV + hv]);
      gates[0] = exp(-(exp(a_log[hv]) * gdn_softplus(av + dt_bias[hv])));
      gates[1] = rbf(gdn_sigmoid(bv));
    }
    BARRIER();
    const float g = gates[0], beta = gates[1];
    float kk[8], qq[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) { kk[i] = ks[lane * 8 + i]; qq[i] = qs[lane * 8 + i]; }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float kv = 0.0f;
#pragma unroll
      for (int i = 0; i < 8; ++i) { s[j][i] = s[j][i] * g; kv = kv + s[j][i] * kk[i]; }
      kv = sub_group_reduce_add(kv);
      const float delta = (vs[sg * 4 + j] - kv) * beta;
#pragma unroll
      for (int i = 0; i < 8; ++i) s[j][i] = s[j][i] + kk[i] * delta;
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float o = 0.0f;
#pragma unroll
      for (int i = 0; i < 8; ++i) o = o + s[j][i] * qq[i];
      o = sub_group_reduce_add(o);
      if (lane == 0) ys[sg * 4 + j] = rbf(o);
    }
    BARRIER();
    if (sg == 0) {
      float ss = 0.0f;
#pragma unroll
      for (int i = 0; i < 8; ++i) { const float yv = ys[lane * 8 + i]; ss = ss + yv * yv; }
      ss = sub_group_reduce_add(ss);
      if (lane == 0) rinv_s = 1.0f / sqrt(ss / (float)DV + eps);
    }
    BARRIER();
    if (t < DV) {
      const float nw = (flags & 2) ? ((__global const float*)norm_w)[t] : bf2f(((__global const ushort*)norm_w)[t]);
      const float weighted = rbf(ys[t] * rinv_s) * nw;
      const float yn = (flags & 4) ? weighted : rbf(weighted);
      const float zv = bf2f(zp[(long)r * NV * DV + hv * DV + t]);
      const float o = rbf(yn * (gate_sigmoid ? gdn_sigmoid(zv) : gdn_silu(zv)));
      out[(long)r * NV * DV + hv * DV + t] = f2bf(o);
    }
    BARRIER();
  }
}

// GDN commit: advances `state` in place for exactly r = 0..*d_acc_cnt - 1.
Q4_SG16 Q4_WG(512) __kernel void q4_gdn_commit_state(
    __global const ushort* qkv, __global const ushort* bp, __global const ushort* ap,
    __global const ushort* cs, __global const void* cw, __global const float* a_log, __global const float* dt_bias,
    __global float* state, __global const int* d_acc_cnt, int NK, int NV, int flags) {
  __local float ks[DK], vs[DV];
  __local float gates[2];
  const int rows = d_acc_cnt[0];
  if (rows <= 0) return;
  const int C = 2 * NK * DK + NV * DV;
  const int hv = (int)get_group_id(0), hk = hv / (NV / NK);
  const int t = (int)get_local_id(0), sg = (int)get_sub_group_id(), lane = (int)get_sub_group_local_id();
  int c = -1;
  if (t >= DK && t < 2 * DK) c = NK * DK + hk * DK + (t - DK);
  else if (t >= 2 * DK && t < 2 * DK + DV) c = 2 * NK * DK + hv * DV + (t - 2 * DK);
  const long sbase = (long)hv * DV * DK;
  float s[4][8];
#pragma unroll
  for (int j = 0; j < 4; ++j)
#pragma unroll
    for (int i = 0; i < 8; ++i) s[j][i] = state[sbase + (long)(sg * 4 + j) * DK + lane * 8 + i];

  for (int r = 0; r < rows; ++r) {
    if (c >= 0) {
      float acc = 0.0f;
#pragma unroll
      for (int tap = 0; tap < TAPS; ++tap) {
        const int at = r + tap;
        const float xv = at < TAPS - 1 ? bf2f(cs[(long)at * C + c]) : bf2f(qkv[(long)(at - (TAPS - 1)) * C + c]);
        const float wv = (flags & 1) ? ((__global const float*)cw)[c * TAPS + tap]
                                     : bf2f(((__global const ushort*)cw)[c * TAPS + tap]);
        acc = acc + wv * xv;
      }
      const float conv = (flags & 8) ? rbf(acc) : acc;
      const float act = rbf(gdn_silu(conv));
      if (t < 2 * DK) ks[t - DK] = act;
      else vs[t - 2 * DK] = act;
    }
    BARRIER();
    if (sg == 1) {
      float v8[8], ss = 0.0f;
#pragma unroll
      for (int i = 0; i < 8; ++i) { v8[i] = ks[lane * 8 + i]; ss = ss + v8[i] * v8[i]; }
      ss = sub_group_reduce_add(ss);
      const float inv = 1.0f / sqrt(ss + 1e-6f);
#pragma unroll
      for (int i = 0; i < 8; ++i) ks[lane * 8 + i] = v8[i] * inv;
    } else if (sg == 2 && lane == 0) {
      const float bv = bf2f(bp[(long)r * NV + hv]);
      const float av = bf2f(ap[(long)r * NV + hv]);
      gates[0] = exp(-(exp(a_log[hv]) * gdn_softplus(av + dt_bias[hv])));
      gates[1] = rbf(gdn_sigmoid(bv));
    }
    BARRIER();
    const float g = gates[0], beta = gates[1];
    float kk[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) kk[i] = ks[lane * 8 + i];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float kv = 0.0f;
#pragma unroll
      for (int i = 0; i < 8; ++i) { s[j][i] = s[j][i] * g; kv = kv + s[j][i] * kk[i]; }
      kv = sub_group_reduce_add(kv);
      const float delta = (vs[sg * 4 + j] - kv) * beta;
#pragma unroll
      for (int i = 0; i < 8; ++i) s[j][i] = s[j][i] + kk[i] * delta;
    }
    BARRIER();
  }
#pragma unroll
  for (int j = 0; j < 4; ++j)
#pragma unroll
    for (int i = 0; i < 8; ++i) state[sbase + (long)(sg * 4 + j) * DK + lane * 8 + i] = s[j][i];
}

__kernel void q4_gdn_conv_tail_dev(__global const ushort* qkv, __global ushort* tail,
                                   __global const int* d_acc_cnt, int C) {
  const int c = (int)get_global_id(0);
  const int rows = d_acc_cnt[0];
  if (c >= C || rows <= 0) return;
  ushort old[TAPS - 1], nv[TAPS - 1];
#pragma unroll
  for (int i = 0; i < TAPS - 1; ++i) old[i] = tail[(long)i * C + c];
#pragma unroll
  for (int i = 0; i < TAPS - 1; ++i) {
    const int src = rows + i;
    nv[i] = src < TAPS - 1 ? old[src] : qkv[(long)(src - (TAPS - 1)) * C + c];
  }
#pragma unroll
  for (int i = 0; i < TAPS - 1; ++i) tail[(long)i * C + c] = nv[i];
}

// Copy target hidden tap d_mixed[r, d] -> d_taps[r, slot * D + d].  global = (D, rows)
__kernel void q4_tap_copy_slot(__global const ushort* src, __global ushort* dst, int rows, int D,
                               int num_taps, int slot) {
  const int d = (int)get_global_id(0), r = (int)get_global_id(1);
  if (d >= D || r >= rows) return;
  dst[((long)r * num_taps + slot) * D + d] = src[(long)r * D + d];
}

// Exact greedy acceptance over B verified rows.
// d_spec_out[0] = accepted_count (1..B), d_spec_out[1..acc] = accepted tokens, d_next_anchor[0] = last accepted.
__kernel void q4_spec_accept_greedy(__global const int* d_tokens, __global const int* d_argmax,
                                    __global int* d_spec_out, __global int* d_next_anchor, int B) {
  if (get_global_id(0) != 0) return;
  int acc = 1;
  int last = d_argmax[0];
  d_spec_out[1] = last;
  for (int i = 0; i < B - 1; ++i) {
    if (d_argmax[i] != d_tokens[i + 1]) break;
    last = d_argmax[i + 1];
    d_spec_out[1 + acc] = last;
    ++acc;
  }
  d_spec_out[0] = acc;
  d_next_anchor[0] = last;
}

__kernel void q4_advance_pos_dev(__global int* d_pos, __global const int* d_acc_cnt) {
  if (get_global_id(0) == 0) d_pos[0] += d_acc_cnt[0];
}

__kernel void q4_copy_i32(__global const int* src, __global int* dst) {
  if (get_global_id(0) == 0) dst[0] = src[0];
}

// --- DFlash2 5-layer drafter kernels ------------------------------------------------------------
__kernel void df_prepare_draft_ids(__global const int* d_anchor, __global int* d_block_ids,
                                   int B, int mask_id) {
  const int i = (int)get_global_id(0);
  if (i < B) d_block_ids[i] = (i == 0) ? d_anchor[0] : mask_id;
}

Q4_SG16 Q4_WG(256) __kernel void df_rmsnorm(__global const ushort* x, __global const ushort* w,
                                            __global ushort* out, int width, float eps) {
  __local float scratch[16];
  const long row = (long)get_group_id(0) * width;
  const int t = (int)get_local_id(0);
  float ss = 0.0f;
  for (int i = t; i < width; i += 256) {
    const float v = bf2f(x[row + i]);
    ss = fma(v, v, ss);
  }
  ss = wg_sum(ss, scratch);
  const float rinv = rms_scale(ss, width, eps);
  for (int i = t; i < width; i += 256) {
    out[row + i] = f2bf(bf2f(w[i]) * rbf(bf2f(x[row + i]) * rinv));
  }
}

__kernel void df_grouped_conv(__global const ushort* x, __global const ushort* dyn,
                              __global const ushort* base, __global const ushort* residual,
                              __global ushort* out, int width, int block, int groups, int side,
                              int has_residual) {
  const int ch = (int)get_global_id(0), r = (int)get_global_id(1);
  if (ch >= width) return;
  const int group = ch / (width / groups);
  __global const ushort* d = dyn + (long)r * 4 * groups + side * 2 * groups;
  const float c0 = rbf(bf2f(base[(long)side * 2 * width + ch]) + bf2f(d[group]));
  const float c1 = rbf(bf2f(base[(long)(side * 2 + 1) * width + ch]) + bf2f(d[groups + group]));
  const long at = (long)r * width + ch;
  float y = rbf(c0 * bf2f(x[at]));
  if (r % block >= 1) y = rbf(y + rbf(c1 * bf2f(x[at - width])));
  if (has_residual) y = rbf(y + bf2f(residual[at]));
  out[at] = f2bf(y);
}

// Per-head RMSNorm + NeoX RoPE for head_dim=128 (128 threads = 1 thread per dim, 8 SGs).
static inline void df_head_norm_rope_128(__global const ushort* src, __global const ushort* w,
                                         int pos, float eps, float theta, __global ushort* dst,
                                         __local float* nrm, __local float* scratch) {
  const int t = (int)get_local_id(0);
  const float v = bf2f(src[t]);
  const float ss = wg_sum(v * v, scratch);
  const float inv = rms_scale(ss, 128, eps);
  nrm[t] = rbf(bf2f(w[t]) * rbf(v * inv));
  BARRIER();
  const int i = t & 63;
  const float angle = (float)pos / pow(theta, (float)(2 * i) / 128.0f);
  const float c = rbf(cos(angle)), s = rbf(sin(angle));
  const float rot = (t < 64) ? -nrm[t + 64] : nrm[t - 64];
  dst[t] = f2bf(rbf(nrm[t] * c) + rbf(rot * s));
  BARRIER();
}

// groups = (KVH, rows_max), local = 128.  d_pos0/d_rows optional (controlled by use_dpos/use_drows).
Q4_SG16 Q4_WG(128) __kernel void df_ctx_kv_append(
    __global const ushort* kr, __global const ushort* vr, __global const ushort* kw,
    __global ushort* k_ring, __global ushort* v_ring, __global const int* d_pos0, int pos0_host,
    int use_dpos, __global const int* d_rows, int use_drows, int KVH, int ring, float eps, float theta) {
  __local float nrm[128];
  __local float scratch[8];
  const int head = (int)get_group_id(0), row = (int)get_group_id(1), t = (int)get_local_id(0);
  if (use_drows && row >= d_rows[0]) return;
  const int pos = (use_dpos ? d_pos0[0] : pos0_host) + row;
  if (pos < 0) return;
  const long slot = pos % ring;
  const long src = ((long)row * KVH + head) * 128;
  const long dst = (slot * KVH + head) * 128;
  df_head_norm_rope_128(kr + src, kw, pos, eps, theta, k_ring + dst, nrm, scratch);
  v_ring[dst + t] = vr[src + t];
}

// groups = (QH + KVH, B), local = 128.
Q4_SG16 Q4_WG(128) __kernel void df_block_qkv_prep(
    __global const ushort* qr, __global const ushort* kr, __global const ushort* vr,
    __global const ushort* qw, __global const ushort* kw, __global ushort* q_out,
    __global ushort* k_blk, __global ushort* v_blk, __global const int* d_anchor_pos,
    int QH, int KVH, float eps, float theta) {
  __local float nrm[128];
  __local float scratch[8];
  const int unit = (int)get_group_id(0), row = (int)get_group_id(1), t = (int)get_local_id(0);
  const int pos = d_anchor_pos[0] + row;
  if (unit < QH) {
    const long off = ((long)row * QH + unit) * 128;
    df_head_norm_rope_128(qr + off, qw, pos, eps, theta, q_out + off, nrm, scratch);
    return;
  }
  const long off = ((long)row * KVH + (unit - QH)) * 128;
  df_head_norm_rope_128(kr + off, kw, pos, eps, theta, k_blk + off, nrm, scratch);
  v_blk[off + t] = vr[off + t];
}

// Single-pass sliding-window GQA over context ring + draft block (head_dim=128).
// groups = (QH, B), local = 128 (8 sub-groups; each SG scores a strided subset of keys,
// accumulates online softmax over its subset, then 8 SGs merge in SLM!).
Q4_SG16 Q4_WG(128) __kernel void df_sliding_gqa(
    __global const ushort* q, __global const ushort* kb, __global const ushort* vb,
    __global const ushort* k_ring, __global const ushort* v_ring, __global ushort* out,
    __global const int* d_ctx_end, int B, int QH, int KVH, int window, int ring, int is_causal) {
  __local float qs[128];
  __local float s_acc[8][128];
  __local float s_mx[8];
  __local float s_tot[8];
  const int head = (int)get_group_id(0), row = (int)get_group_id(1);
  const int t = (int)get_local_id(0), sg = (int)get_sub_group_id(), lane = (int)get_sub_group_local_id();
  const int kh = head / (QH / KVH);
  const long qoff = ((long)row * QH + head) * 128;
  qs[t] = bf2f(q[qoff + t]);
  BARRIER();
  const int ctx_end = max(d_ctx_end[0], 0);
  const int lo = ctx_end > ring - 1 ? ctx_end - (ring - 1) : 0;
  const int pos_q = ctx_end + row;
  const int row_lo = max(lo, pos_q + 1 > window ? pos_q + 1 - window : 0);
  const int retained = ctx_end - row_lo;
  const int blk_keys = is_causal ? (row + 1) : B;
  const int total_keys = retained + blk_keys;
  const float scale = 1.0f / sqrt(128.0f);

  float acc[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) acc[i] = 0.0f;
  float mx = -INFINITY, tot = 0.0f;

  // Each of 8 sub-groups handles keys k = sg, sg + 8, ...
  // Within each sub-group of 16 lanes, lane owns 8 dims: lane*8 .. lane*8 + 7!
  const float8 q8 = vload8(lane, qs);
  for (int kidx = sg; kidx < total_keys; kidx += 8) {
    const int is_ctx = kidx < retained;
    const long krow = is_ctx ? ((long)(row_lo + kidx) % ring) : (long)(kidx - retained);
    const long kv_off = (krow * KVH + kh) * 128 + lane * 8;
    const float8 k8 = ld8((is_ctx ? k_ring : kb) + kv_off);
    float dot = fma8(q8, k8, 0.0f);
    dot = sub_group_reduce_add(dot);
    const float sc = dot * scale;
    const float next = fmax(mx, sc);
    const float ow = (mx == -INFINITY) ? 0.0f : exp(mx - next);
    const float pw = exp(sc - next);
    tot = fma(tot, ow, pw);
    mx = next;
    const float8 v8 = ld8((is_ctx ? v_ring : vb) + kv_off);
    acc[0] = fma(pw, v8.s0, acc[0] * ow); acc[1] = fma(pw, v8.s1, acc[1] * ow);
    acc[2] = fma(pw, v8.s2, acc[2] * ow); acc[3] = fma(pw, v8.s3, acc[3] * ow);
    acc[4] = fma(pw, v8.s4, acc[4] * ow); acc[5] = fma(pw, v8.s5, acc[5] * ow);
    acc[6] = fma(pw, v8.s6, acc[6] * ow); acc[7] = fma(pw, v8.s7, acc[7] * ow);
  }
  for (int i = 0; i < 8; ++i) s_acc[sg][lane * 8 + i] = acc[i];
  if (lane == 0) { s_mx[sg] = mx; s_tot[sg] = tot; }
  BARRIER();

  // Merge 8 sub-groups: thread t owns output dim t (0..127)
  float gm = -INFINITY;
  for (int w = 0; w < 8; ++w) gm = fmax(gm, s_mx[w]);
  float gsum = 0.0f, gval = 0.0f;
  for (int w = 0; w < 8; ++w) {
    if (s_mx[w] == -INFINITY) continue;
    const float pw = exp(s_mx[w] - gm);
    gsum = fma(s_tot[w], pw, gsum);
    gval = fma(s_acc[w][t], pw, gval);
  }
  out[qoff + t] = (gsum > 0.0f) ? f2bf(gval / gsum) : (ushort)0;
}

__kernel void df_silu_mul(__global const ushort* gate, __global const ushort* up,
                          __global ushort* out, int count) {
  const int i = (int)get_global_id(0);
  if (i >= count) return;
  out[i] = f2bf(rbf(hc_silu(bf2f(gate[i]))) * bf2f(up[i]));
}

// Top-k (k <= 16) per row of BF16 logits [rows, width] (groups = rows, local = 256).
static inline int df_beats(float a, int ia, float b, int ib) { return a > b || (a == b && ia < ib); }

Q4_SG16 Q4_WG(256) __kernel void df_topk16_bf16(
    __global const ushort* logits, __global const uint* shortlist, int has_shortlist,
    __global float* out_vals, __global uint* out_ids, int width, int k) {
  __local float hv[256];
  __local int hi[256], ht[256];
  __local int nonfinite;
  const int row = (int)get_group_id(0), t = (int)get_local_id(0);
  __global const ushort* x = logits + (long)row * width;
  if (t == 0) nonfinite = 0;
  BARRIER();
  float v[16];
  int id[16];
#pragma unroll
  for (int j = 0; j < 16; ++j) { v[j] = -INFINITY; id[j] = 0x7fffffff; }
  for (int tok = t; tok < width; tok += 256) {
    const ushort raw = x[tok];
    if ((raw & 0x7f80u) == 0x7f80u) { nonfinite = 1; continue; }
    const float score = bf2f(raw);
    if (!df_beats(score, tok, v[15], id[15])) continue;
    int j = 15;
    while (j > 0 && df_beats(score, tok, v[j - 1], id[j - 1])) {
      v[j] = v[j - 1]; id[j] = id[j - 1]; --j;
    }
    v[j] = score; id[j] = tok;
  }
  BARRIER();
  __global float* vo = out_vals + (long)row * k;
  __global uint* io = out_ids + (long)row * k;
  if (nonfinite) {
    if (t < k) { vo[t] = -INFINITY; io[t] = 0xffffffffu; }
    return;
  }
  int ptr = 0;
  for (int pick = 0; pick < k; ++pick) {
    hv[t] = ptr < 16 ? v[ptr] : -INFINITY;
    hi[t] = ptr < 16 ? id[ptr] : 0x7fffffff;
    ht[t] = t;
    BARRIER();
    for (int o = 128; o > 0; o >>= 1) {
      if (t < o && df_beats(hv[t + o], hi[t + o], hv[t], hi[t])) {
        hv[t] = hv[t + o]; hi[t] = hi[t + o]; ht[t] = ht[t + o];
      }
      BARRIER();
    }
    if (t == 0) {
      const int local_id = hi[0];
      const int have = local_id != 0x7fffffff;
      vo[pick] = have ? hv[0] : -INFINITY;
      io[pick] = !have ? 0xffffffffu : (has_shortlist ? shortlist[local_id] : (uint)local_id);
    }
    const int won = ht[0];
    BARRIER();
    if (t == won) ++ptr;
  }
}

// Greedy bigram selector walk: groups = 1, local = 256 (supports rank <= 256; Qwen4-DFlash2 rank = 256).
Q4_SG16 Q4_WG(256) __kernel void df_selector_walk(
    __global const float* uv, __global const uint* ui, __global const ushort* h,
    __global const ushort* A, __global const ushort* B_cb, int has_cb,
    __global const int* anchor, __global int* seq, int slots, int rank, int top,
    int vocab, float softcap) {
  __local float part[16][16];
  __local int prev;
  const int t = (int)get_local_id(0), lane = (int)get_sub_group_local_id(), sg = (int)get_sub_group_id();
  if (!has_cb) {
    if (t == 0) {
      seq[0] = anchor[0];
      for (int e = 0; e < slots; ++e) {
        const uint c = ui[(long)e * top];
        seq[1 + e] = c < (uint)vocab ? (int)c : -1;
      }
    }
    return;
  }
  if (t == 0) { prev = anchor[0]; seq[0] = prev; }
  BARRIER();
  for (int e = 0; e < slots; ++e) {
    const int p = prev;
    if (p < 0 || p >= vocab) {
      if (t == 0) seq[1 + e] = -1;
      BARRIER();
      continue;
    }
    const float ah = (t < rank) ? rbf(bf2f(A[(long)p * rank + t]) * bf2f(h[(long)e * rank + t])) : 0.0f;
    for (int c = 0; c < top; ++c) {
      const uint cand = ui[(long)e * top + c];
      const float bv = (t < rank && cand < (uint)vocab) ? bf2f(B_cb[(long)cand * rank + t]) : 0.0f;
      const float s = sub_group_reduce_add(ah * bv);
      if (lane == 0) part[sg][c] = s;
    }
    BARRIER();
    if (t == 0) {
      float best = -INFINITY;
      int best_id = -1;
      for (int c = 0; c < top; ++c) {
        const uint cand = ui[(long)e * top + c];
        if (cand >= (uint)vocab) continue;
        float s = uv[(long)e * top + c];
        for (int w = 0; w < 16; ++w) s = s + part[w][c];
        if (softcap > 0.0f) s = softcap * tanh(s / softcap);
        if (isfinite(s) && s > best) { best = s; best_id = (int)cand; }
      }
      prev = best_id;
      seq[1 + e] = best_id;
    }
    BARRIER();
  }
}

// ================================================================================================
// Probe-only: streaming read bandwidth.  q4_bw_read(src, sink, n_uint4)  grid-stride uint4 reads.
// ================================================================================================
Q4_WG(256) __kernel void q4_bw_read(__global const uint4* src, __global uint* sink, ulong n) {
  const ulong gid = get_global_id(0), gsz = get_global_size(0);
  uint acc = 0u;
  for (ulong i = gid; i < n; i += gsz) {
    const uint4 v = src[i];
    acc ^= v.x ^ v.y ^ v.z ^ v.w;
  }
  sink[gid] = acc;
}
