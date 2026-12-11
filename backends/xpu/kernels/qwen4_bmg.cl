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
  const uint bits = as_uint(x);
  if ((bits & 0x7fffffffu) > 0x7f800000u) return (ushort)((bits >> 16) | 0x40u);
  return (ushort)((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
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
// OCP FP8 E4M3 (fn): bias 7, S.1111.111 is NaN.
static inline float e4m3_to_f(uint code) {
  const uint e = (code >> 3) & 15u, m = code & 7u;
  if (e == 15u && m == 7u) return as_float(0x7fc00000u);
  const float v = e == 0u ? (float)m * 0x1p-9f : as_float(((e + 120u) << 23) | (m << 20));
  return (code & 128u) ? -v : v;
}
// OCP MX UE8M0 exponent: 2^(u-127); 0xFF (NaN) is treated as a zero scale.
static inline float ue8m0_to_f(uint u) {
  if (u == 255u) return 0.0f;
  if (u == 0u) return as_float(0x00400000u);
  return as_float(u << 23);
}
// FP4 E2M1: {0, .5, 1, 1.5, 2, 3, 4, 6} with a sign bit.
static inline float fp4_to_f(uint code) {
  const uint e = (code >> 1) & 3u, m = code & 1u;
  const float v = e == 0u ? (m ? 0.5f : 0.0f) : as_float(((e + 126u) << 23) | (m << 22));
  return (code & 8u) ? -v : v;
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
