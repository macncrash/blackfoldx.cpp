// Intel Arc Pro B-series (Battlemage Xe2, target `bmg`) OpenCL C 3.0 kernels for Inkling-2-Mini.
// Architecture: 24-layer MoE (128 NVFP4 experts, top-8, H=2304, I=1152) with 3-pass looped core
// (layers 6..17 -> 48 visits), Block AttnRes, 4-tap static/dynamic sconv, sliding/global GQA
// (24 Q / 8 KV / head_dim=128) with L2-clip, relative bias table, sink + output gate, and softcapped
// final logits.  Supports Level Zero in-order CommandList graph replay + Xe2 XMX DPAS prefill.

#define SG 16
#define Q_SG16 __attribute__((intel_reqd_sub_group_size(16)))
#define Q_WG(N) __attribute__((reqd_work_group_size(N, 1, 1)))
#define BARRIER() barrier(CLK_LOCAL_MEM_FENCE)

#define K_HD 128
#define K_REL 16
#define K_EXTENT 1024
#define K_TAPS 4
#define K_RANK 64
#define K_MAX_BLOCKS 8

static inline float bf2f(ushort u) { return as_float((uint)u << 16); }
static inline ushort f2bf(float x) { return intel_convert_bfloat16_as_ushort(x); }
static inline float rbf(float x) { return bf2f(f2bf(x)); }

static inline float8 ld8(__global const ushort* p) {
  const uint4 v = vload4(0, (__global const uint*)p);
  return as_float8((uint8)(v.x << 16, v.x & 0xffff0000u, v.y << 16, v.y & 0xffff0000u,
                           v.z << 16, v.z & 0xffff0000u, v.w << 16, v.w & 0xffff0000u));
}

static inline float fma8(float8 a, float8 b, float acc) {
  acc = fma(a.s0, b.s0, acc); acc = fma(a.s1, b.s1, acc);
  acc = fma(a.s2, b.s2, acc); acc = fma(a.s3, b.s3, acc);
  acc = fma(a.s4, b.s4, acc); acc = fma(a.s5, b.s5, acc);
  acc = fma(a.s6, b.s6, acc); acc = fma(a.s7, b.s7, acc);
  return acc;
}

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
  float m = -1e30f;
  const uint nsg = get_num_sub_groups();
  for (uint w = 0; w < nsg; ++w) m = fmax(m, scratch[w]);
  BARRIER();
  return m;
}

// Branchless OCP FP8 E4M3 and FP4 E2M1 decoders (100% bit-exact)
static inline float e4m3_to_f(uint code) {
  const uint em = code & 0x7fu;
  const uint s = (code & 0x80u) << 24;
  if (em == 0x7fu) return as_float(s | 0x7fc00000u);
  if (em < 8u) return as_float(s | as_uint((float)em * 0x1p-9f));
  return as_float(s | ((em + 0x3c0u) << 20));
}

static inline float fp4_to_f(uint nib) {
  const uint c3 = nib & 7u;
  const uint mag = (c3 >= 2u) ? ((c3 + 252u) << 22) : (c3 ? 0x3f000000u : 0u);
  return as_float(mag | ((nib & 8u) << 28));
}

static inline float nvfp4_dot_x(uint4 wv, uint s0, uint s1, float8 x0, float8 x1, float8 x2, float8 x3, float acc) {
  float p0 = 0.0f;
  p0 = fma(x0.s0, fp4_to_f(wv.x & 15u), p0);        p0 = fma(x0.s1, fp4_to_f((wv.x >> 4) & 15u), p0);
  p0 = fma(x0.s2, fp4_to_f((wv.x >> 8) & 15u), p0); p0 = fma(x0.s3, fp4_to_f((wv.x >> 12) & 15u), p0);
  p0 = fma(x0.s4, fp4_to_f((wv.x >> 16) & 15u), p0);p0 = fma(x0.s5, fp4_to_f((wv.x >> 20) & 15u), p0);
  p0 = fma(x0.s6, fp4_to_f((wv.x >> 24) & 15u), p0);p0 = fma(x0.s7, fp4_to_f(wv.x >> 28), p0);
  p0 = fma(x1.s0, fp4_to_f(wv.y & 15u), p0);        p0 = fma(x1.s1, fp4_to_f((wv.y >> 4) & 15u), p0);
  p0 = fma(x1.s2, fp4_to_f((wv.y >> 8) & 15u), p0); p0 = fma(x1.s3, fp4_to_f((wv.y >> 12) & 15u), p0);
  p0 = fma(x1.s4, fp4_to_f((wv.y >> 16) & 15u), p0);p0 = fma(x1.s5, fp4_to_f((wv.y >> 20) & 15u), p0);
  p0 = fma(x1.s6, fp4_to_f((wv.y >> 24) & 15u), p0);p0 = fma(x1.s7, fp4_to_f(wv.y >> 28), p0);
  float p1 = 0.0f;
  p1 = fma(x2.s0, fp4_to_f(wv.z & 15u), p1);        p1 = fma(x2.s1, fp4_to_f((wv.z >> 4) & 15u), p1);
  p1 = fma(x2.s2, fp4_to_f((wv.z >> 8) & 15u), p1); p1 = fma(x2.s3, fp4_to_f((wv.z >> 12) & 15u), p1);
  p1 = fma(x2.s4, fp4_to_f((wv.z >> 16) & 15u), p1);p1 = fma(x2.s5, fp4_to_f((wv.z >> 20) & 15u), p1);
  p1 = fma(x2.s6, fp4_to_f((wv.z >> 24) & 15u), p1);p1 = fma(x2.s7, fp4_to_f(wv.z >> 28), p1);
  p1 = fma(x3.s0, fp4_to_f(wv.w & 15u), p1);        p1 = fma(x3.s1, fp4_to_f((wv.w >> 4) & 15u), p1);
  p1 = fma(x3.s2, fp4_to_f((wv.w >> 8) & 15u), p1); p1 = fma(x3.s3, fp4_to_f((wv.w >> 12) & 15u), p1);
  p1 = fma(x3.s4, fp4_to_f((wv.w >> 16) & 15u), p1);p1 = fma(x3.s5, fp4_to_f((wv.w >> 20) & 15u), p1);
  p1 = fma(x3.s6, fp4_to_f((wv.w >> 24) & 15u), p1);p1 = fma(x3.s7, fp4_to_f(wv.w >> 28), p1);
  acc = fma(p0, e4m3_to_f(s0), acc);
  return fma(p1, e4m3_to_f(s1), acc);
}

static inline float ue8m0_to_f(uint e) {
  return (e == 0u) ? 0x1p-127f : as_float(e << 23);
}

static inline float mxfp8_dot_x(uint4 w0, uint4 w1, uint sc, float8 x0, float8 x1, float8 x2, float8 x3, float acc) {
  float p = 0.0f;
  p = fma(x0.s0, e4m3_to_f(w0.x & 0xffu), p);         p = fma(x0.s1, e4m3_to_f((w0.x >> 8) & 0xffu), p);
  p = fma(x0.s2, e4m3_to_f((w0.x >> 16) & 0xffu), p); p = fma(x0.s3, e4m3_to_f(w0.x >> 24), p);
  p = fma(x0.s4, e4m3_to_f(w0.y & 0xffu), p);         p = fma(x0.s5, e4m3_to_f((w0.y >> 8) & 0xffu), p);
  p = fma(x0.s6, e4m3_to_f((w0.y >> 16) & 0xffu), p); p = fma(x0.s7, e4m3_to_f(w0.y >> 24), p);
  p = fma(x1.s0, e4m3_to_f(w0.z & 0xffu), p);         p = fma(x1.s1, e4m3_to_f((w0.z >> 8) & 0xffu), p);
  p = fma(x1.s2, e4m3_to_f((w0.z >> 16) & 0xffu), p); p = fma(x1.s3, e4m3_to_f(w0.z >> 24), p);
  p = fma(x1.s4, e4m3_to_f(w0.w & 0xffu), p);         p = fma(x1.s5, e4m3_to_f((w0.w >> 8) & 0xffu), p);
  p = fma(x1.s6, e4m3_to_f((w0.w >> 16) & 0xffu), p); p = fma(x1.s7, e4m3_to_f(w0.w >> 24), p);
  p = fma(x2.s0, e4m3_to_f(w1.x & 0xffu), p);         p = fma(x2.s1, e4m3_to_f((w1.x >> 8) & 0xffu), p);
  p = fma(x2.s2, e4m3_to_f((w1.x >> 16) & 0xffu), p); p = fma(x2.s3, e4m3_to_f(w1.x >> 24), p);
  p = fma(x2.s4, e4m3_to_f(w1.y & 0xffu), p);         p = fma(x2.s5, e4m3_to_f((w1.y >> 8) & 0xffu), p);
  p = fma(x2.s6, e4m3_to_f((w1.y >> 16) & 0xffu), p); p = fma(x2.s7, e4m3_to_f(w1.y >> 24), p);
  p = fma(x3.s0, e4m3_to_f(w1.z & 0xffu), p);         p = fma(x3.s1, e4m3_to_f((w1.z >> 8) & 0xffu), p);
  p = fma(x3.s2, e4m3_to_f((w1.z >> 16) & 0xffu), p); p = fma(x3.s3, e4m3_to_f(w1.z >> 24), p);
  p = fma(x3.s4, e4m3_to_f(w1.w & 0xffu), p);         p = fma(x3.s5, e4m3_to_f((w1.w >> 8) & 0xffu), p);
  p = fma(x3.s6, e4m3_to_f((w1.w >> 16) & 0xffu), p); p = fma(x3.s7, e4m3_to_f(w1.w >> 24), p);
  return fma(p, ue8m0_to_f(sc), acc);
}

static inline float query_scale(int c) {
  return (c == 2304) ? (1.0f / 48.0f) : rsqrt((float)c);
}

// ================================================================================================
// 1. Embedding + Block AttnRes Mix + Loop AR / Messages / Gate
// ================================================================================================
Q_SG16 Q_WG(256) __kernel void ink2_embed(__global const int* ids, __global const ushort* table,
                                          __global const ushort* norm_w, __global ushort* out,
                                          int C, float eps) {
  __local float scratch[16];
  const long row = (long)get_group_id(0);
  const int t = (int)get_local_id(0);
  const int tok = ids[row];
  __global const ushort* e = table + (long)tok * C;
  float ss = 0.0f;
  for (int c = t; c < C; c += 256) {
    const float v = bf2f(e[c]);
    ss = fma(v, v, ss);
  }
  const float r = rsqrt(wg_sum(ss, scratch) / (float)C + eps);
  for (int c = t; c < C; c += 256) {
    out[row * C + c] = f2bf(bf2f(norm_w[c]) * (bf2f(e[c]) * r));
  }
}

// Block AttnRes Mix + RMSNorm: Grid D1(rows), Local D1(256).
// blocks_ptrs: device array of up to 8 BF16 [rows, C] pointers.
Q_SG16 Q_WG(256) __kernel void ink2_mix_blocks(
    __global const ushort* __global const* blocks, __global const void* partial, int partial_bf16,
    __global const float* query, int has_query, __global const ushort* norm0,
    __global const ushort* norm1, __global const ushort* norm2, __global ushort* out,
    int n_blocks, int nq, int rows, int C, float eps) {
  __local float scratch[16];
  __local float rr[K_MAX_BLOCKS + 1];
  __local float wts[3][K_MAX_BLOCKS + 1];
  const long row = (long)get_group_id(0);
  const int t = (int)get_local_id(0);
  const int n = n_blocks + 1;
  if (has_query) {
    for (int j = 0; j < n; ++j) {
      float ss = 0.0f;
      for (int c = t; c < C; c += 256) {
        const float x = (j < n_blocks)
                            ? bf2f(blocks[j][row * C + c])
                            : (partial_bf16 ? bf2f(((__global const ushort*)partial)[row * C + c])
                                            : ((__global const float*)partial)[row * C + c]);
        ss = fma(x, x, ss);
      }
      const float s = wg_sum(ss, scratch);
      if (t == 0) rr[j] = rsqrt(s / (float)C + 1e-6f);
      BARRIER();
    }
    const float qs = query_scale(C);
    for (int j = 0; j < n; ++j) {
      float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f;
      const float invj = rr[j];
      for (int c = t; c < C; c += 256) {
        const float x = (j < n_blocks)
                            ? bf2f(blocks[j][row * C + c])
                            : (partial_bf16 ? bf2f(((__global const ushort*)partial)[row * C + c])
                                            : ((__global const float*)partial)[row * C + c]);
        const float xn = x * invj;
        d0 = fma(query[c], xn, d0);
        if (nq > 1) d1 = fma(query[(long)C + c], xn, d1);
        if (nq > 2) d2 = fma(query[(long)2 * C + c], xn, d2);
      }
      const float s0 = wg_sum(d0, scratch);
      if (t == 0) wts[0][j] = s0 * qs;
      if (nq > 1) {
        const float s1 = wg_sum(d1, scratch);
        if (t == 0) wts[1][j] = s1 * qs;
      }
      if (nq > 2) {
        const float s2 = wg_sum(d2, scratch);
        if (t == 0) wts[2][j] = s2 * qs;
      }
      BARRIER();
    }
    if (t < nq) {
      float m = -1e30f, tot = 0.0f;
      for (int j = 0; j < n; ++j) m = fmax(m, wts[t][j]);
      for (int j = 0; j < n; ++j) tot += exp(wts[t][j] - m);
      for (int j = 0; j < n; ++j) wts[t][j] = exp(wts[t][j] - m) / tot;
    }
    BARRIER();
  }
  for (int q = 0; q < nq; ++q) {
    __global const ushort* nw = (q == 0) ? norm0 : ((q == 1) ? norm1 : norm2);
    float ss = 0.0f;
    for (int c = t; c < C; c += 256) {
      float h = 0.0f;
      if (has_query) {
        for (int j = 0; j < n; ++j) {
          const float x = (j < n_blocks)
                              ? bf2f(blocks[j][row * C + c])
                              : (partial_bf16 ? bf2f(((__global const ushort*)partial)[row * C + c])
                                              : ((__global const float*)partial)[row * C + c]);
          h = fma(wts[q][j], x * rr[j], h);
        }
      } else {
        h = partial_bf16 ? bf2f(((__global const ushort*)partial)[row * C + c])
                         : ((__global const float*)partial)[row * C + c];
      }
      ss = fma(h, h, ss);
    }
    const float r = rsqrt(wg_sum(ss, scratch) / (float)C + eps);
    __global ushort* dst = out + ((long)q * rows + row) * C;
    for (int c = t; c < C; c += 256) {
      float h = 0.0f;
      if (has_query) {
        for (int j = 0; j < n; ++j) {
          const float x = (j < n_blocks)
                              ? bf2f(blocks[j][row * C + c])
                              : (partial_bf16 ? bf2f(((__global const ushort*)partial)[row * C + c])
                                              : ((__global const float*)partial)[row * C + c]);
          h = fma(wts[q][j], x * rr[j], h);
        }
      } else {
        h = partial_bf16 ? bf2f(((__global const ushort*)partial)[row * C + c])
                         : ((__global const float*)partial)[row * C + c];
      }
      dst[c] = f2bf(bf2f(nw[c]) * (h * r));
    }
  }
}

// Loop AR half (no final RMSNorm, FP32 output): Grid D1(rows), Local D1(256).
Q_SG16 Q_WG(256) __kernel void ink2_loop_ar(
    __global const ushort* __global const* blocks, __global const void* partial, int partial_bf16,
    __global const float* query, __global float* out, int n_blocks, int nq, int rows, int C, float eps) {
  __local float scratch[16];
  __local float rr[K_MAX_BLOCKS + 1];
  __local float wts[3][K_MAX_BLOCKS + 1];
  const long row = (long)get_group_id(0);
  const int t = (int)get_local_id(0);
  const int n = n_blocks + 1;
  for (int j = 0; j < n; ++j) {
    float ss = 0.0f;
    for (int c = t; c < C; c += 256) {
      const float x = (j < n_blocks)
                          ? bf2f(blocks[j][row * C + c])
                          : (partial_bf16 ? bf2f(((__global const ushort*)partial)[row * C + c])
                                          : ((__global const float*)partial)[row * C + c]);
      ss = fma(x, x, ss);
    }
    const float s = wg_sum(ss, scratch);
    if (t == 0) rr[j] = rsqrt(s / (float)C + eps);
    BARRIER();
  }
  const float qs = query_scale(C);
  for (int j = 0; j < n; ++j) {
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f;
    const float invj = rr[j];
    for (int c = t; c < C; c += 256) {
      const float x = (j < n_blocks)
                          ? bf2f(blocks[j][row * C + c])
                          : (partial_bf16 ? bf2f(((__global const ushort*)partial)[row * C + c])
                                          : ((__global const float*)partial)[row * C + c]);
      const float xn = x * invj;
      d0 = fma(query[c], xn, d0);
      if (nq > 1) d1 = fma(query[(long)C + c], xn, d1);
      if (nq > 2) d2 = fma(query[(long)2 * C + c], xn, d2);
    }
    const float s0 = wg_sum(d0, scratch);
    if (t == 0) wts[0][j] = s0 * qs;
    if (nq > 1) {
      const float s1 = wg_sum(d1, scratch);
      if (t == 0) wts[1][j] = s1 * qs;
    }
    if (nq > 2) {
      const float s2 = wg_sum(d2, scratch);
      if (t == 0) wts[2][j] = s2 * qs;
    }
    BARRIER();
  }
  if (t < nq) {
    float m = -1e30f, tot = 0.0f;
    for (int j = 0; j < n; ++j) m = fmax(m, wts[t][j]);
    for (int j = 0; j < n; ++j) tot += exp(wts[t][j] - m);
    for (int j = 0; j < n; ++j) wts[t][j] = exp(wts[t][j] - m) / tot;
  }
  BARRIER();
  for (int q = 0; q < nq; ++q) {
    __global float* dst = out + ((long)q * rows + row) * C;
    for (int c = t; c < C; c += 256) {
      float h = 0.0f;
      for (int j = 0; j < n; ++j) {
        const float x = (j < n_blocks)
                            ? bf2f(blocks[j][row * C + c])
                            : (partial_bf16 ? bf2f(((__global const ushort*)partial)[row * C + c])
                                            : ((__global const float*)partial)[row * C + c]);
        h = fma(wts[q][j], x * rr[j], h);
      }
      dst[c] = h;
    }
  }
}

// Loop cross-pass messages: Grid D2(rows, 4), Local D1(256).
Q_SG16 Q_WG(256) __kernel void ink2_loop_messages(
    __global const ushort* bank0, __global const ushort* bank1,
    __global const float* qm, __global const float* qkv, __global float* out,
    int rows, int C, float eps) {
  __local float scratch[16];
  __local float inv[2], w[2];
  const long row = (long)get_group_id(0);
  const int role = (int)get_group_id(1);
  const int t = (int)get_local_id(0);
  __global const ushort* b0 = bank0 + row * C;
  __global const ushort* b1 = bank1 + row * C;
  __global const float* rq = (role == 0 || role == 3) ? qm : qkv;
  const int odd = (role == 3 || role == 2) ? 1 : 0;
  float ss0 = 0.0f, ss1 = 0.0f;
  for (int i = t; i < C; i += 256) {
    const float x0 = bf2f(b0[i]), x1 = bf2f(b1[i]);
    ss0 = fma(x0, x0, ss0);
    ss1 = fma(x1, x1, ss1);
  }
  const float t0 = wg_sum(ss0, scratch);
  const float t1 = wg_sum(ss1, scratch);
  if (t == 0) {
    inv[0] = rsqrt(t0 / (float)C + eps);
    inv[1] = rsqrt(t1 / (float)C + eps);
  }
  BARRIER();
  __global const float* query = rq + (long)odd * C;
  float d0 = 0.0f, d1 = 0.0f;
  for (int i = t; i < C; i += 256) {
    const float q = query[i];
    d0 = fma(q, bf2f(b0[i]) * inv[0], d0);
    d1 = fma(q, bf2f(b1[i]) * inv[1], d1);
  }
  const float sd0 = wg_sum(d0, scratch);
  const float sd1 = wg_sum(d1, scratch);
  if (t == 0) {
    const float qs = query_scale(C);
    const float l0 = sd0 * qs, l1 = sd1 * qs;
    const float m = fmax(l0, l1);
    const float e0 = exp(l0 - m), e1 = exp(l1 - m);
    w[0] = e0 / (e0 + e1);
    w[1] = e1 / (e0 + e1);
  }
  BARRIER();
  __global float* dst = out + ((long)role * rows + row) * C;
  for (int i = t; i < C; i += 256) {
    dst[i] = w[0] * (bf2f(b0[i]) * inv[0]) + w[1] * (bf2f(b1[i]) * inv[1]);
  }
}

// Loop gate down: Grid D2(rows, 32), Local D1(256).  zeta[rows, 64] BF16.
Q_SG16 Q_WG(256) __kernel void ink2_loop_gate_down(
    __global const float* h, __global const float* m, __global const ushort* down,
    __global ushort* zeta, int C, float eps) {
  __local float scratch[16];
  __local float inv_h, inv_m;
  const long row = (long)get_group_id(0);
  const int r = 2 * (int)get_group_id(1);
  const int t = (int)get_local_id(0);
  __global const float* hr = h + row * C;
  __global const float* mr = m + row * C;
  float sh = 0.0f, sm = 0.0f;
  for (int i = t; i < C; i += 256) {
    sh = fma(hr[i], hr[i], sh);
    sm = fma(mr[i], mr[i], sm);
  }
  const float th = wg_sum(sh, scratch);
  const float tm = wg_sum(sm, scratch);
  if (t == 0) {
    inv_h = rsqrt(th / (float)C + eps);
    inv_m = rsqrt(tm / (float)C + eps);
  }
  BARRIER();
  float a0 = 0.0f, a1 = 0.0f;
  __global const ushort* d0 = down + (long)r * (2 * C);
  __global const ushort* d1 = d0 + 2 * C;
  for (int i = t; i < 2 * C; i += 256) {
    const int is_m = i >= C;
    const float x = is_m ? mr[i - C] : hr[i];
    const float n = rbf(x * (is_m ? inv_m : inv_h));
    a0 = fma(bf2f(d0[i]), n, a0);
    a1 = fma(bf2f(d1[i]), n, a1);
  }
  const float sa0 = wg_sum(a0, scratch);
  const float sa1 = wg_sum(a1, scratch);
  if (t == 0) {
    zeta[row * K_RANK + r] = f2bf(sa0);
    zeta[row * K_RANK + r + 1] = f2bf(sa1);
  }
}

// Loop gate up: Grid D2(rows, ceil_div(C, 64)), Local D1(64).  out may alias h.
Q_SG16 Q_WG(64) __kernel void ink2_loop_gate_up(
    __global const float* h, __global const float* m, __global const ushort* zeta,
    __global const ushort* forget, __global const ushort* gain, __global float* out, int C) {
  __local float z[K_RANK];
  const long row = (long)get_group_id(0);
  const int t = (int)get_local_id(0);
  z[t] = bf2f(zeta[row * K_RANK + t]);
  BARRIER();
  const int i = (int)get_group_id(1) * 64 + t;
  if (i >= C) return;
  __global const ushort* f = forget + (long)i * K_RANK;
  __global const ushort* g = gain + (long)i * K_RANK;
  float sf = 0.0f, sg = 0.0f;
  for (int r = 0; r < K_RANK; ++r) {
    const float zr = z[r];
    sf = fma(bf2f(f[r]), zr, sf);
    sg = fma(bf2f(g[r]), zr, sg);
  }
  const float fg = tanh(sf), gg = tanh(sg);
  out[row * C + i] = (1.0f - fg) * h[row * C + i] + gg * m[row * C + i];
}

__kernel void ink2_round_bf16_f32(__global float* x, long n) {
  const long i = (long)get_global_id(0);
  if (i < n) x[i] = rbf(x[i]);
}

__kernel void ink2_inc_pos(__global int* d_pos, int delta) {
  if (get_global_id(0) == 0) d_pos[0] += delta;
}

// ================================================================================================
// 2. Short Causal Conv (4 taps, FP32 [3, C] state)
// ================================================================================================
// Grid: D1(ceil_div(C, 128)), Local: D1(128).
Q_WG(128) __kernel void ink2_conv(
    __global const ushort* x, __global float* state, __global const ushort* w,
    __global const float* dyn, int has_dyn, __global const ushort* base, int has_base,
    __global float* resid, __global ushort* out, int heads, int C, int rows, int mode) {
  const int c = (int)get_global_id(0);
  if (c >= C) return;
  const int hd = has_dyn ? (c / (C / heads)) : 0;
  float h0 = state[c], h1 = state[C + c], h2 = state[2 * C + c];
  for (int t = 0; t < rows; ++t) {
    const long at = (long)t * C + c;
    const float xv = bf2f(x[at]);
    float y;
    if (has_dyn) {
      __global const float* d = dyn + ((long)t * heads + hd) * K_TAPS;
      y = (bf2f(w[c]) + d[0]) * xv + (bf2f(w[C + c]) + d[1]) * h2;
      y = y + (bf2f(w[2 * C + c]) + d[2]) * h1;
      y = y + (bf2f(w[3 * C + c]) + d[3]) * h0;
      y = (y + xv) * (1.0f / 3.0f);
    } else {
      __global const ushort* wc = w + (long)c * K_TAPS;
      y = bf2f(wc[0]) * h0 + bf2f(wc[1]) * h1;
      y = y + bf2f(wc[2]) * h2;
      y = y + bf2f(wc[3]) * xv;
      y = (y + xv) * 0.44721359549995793f;  // 1 / sqrt(5)
    }
    if (mode == 0) out[at] = f2bf(y);
    else if (mode == 1) resid[at] = (has_base ? bf2f(base[at]) : 0.0f) + rbf(y);
    else out[at] = f2bf(resid[at] + rbf(y));
    h0 = h1; h1 = h2; h2 = xv;
  }
  state[c] = h0;
  state[C + c] = h1;
  state[2 * C + c] = h2;
}

// ================================================================================================
// 3. Attention: Prep (L2-clip + log-tau + V RMSNorm), Rel-Table, Single-Pass Attend
// ================================================================================================
// Grid: D2(heads + 2 * kv_heads, rows), Local: D1(128).
Q_SG16 Q_WG(128) __kernel void ink2_attn_prep_dp(
    __global const ushort* q_raw, __global const ushort* k_raw, __global const ushort* v_raw,
    __global const ushort* rel_raw, __global const ushort* q_scale, __global const ushort* rel_scale,
    __global const int* d_pos, __global ushort* q_out, __global ushort* rel_out,
    __global ushort* kc, __global ushort* vc, int heads, int kv_heads, int ring, int is_global,
    float qk_clip, float rel_clip, float floor_pos, float alpha, float eps) {
  __local float scratch[8];
  const int y = (int)get_group_id(0), row = (int)get_group_id(1), d = (int)get_local_id(0);
  const int pos = d_pos[0] + row;
  const float tau = is_global ? (1.0f + alpha * log(fmax((float)(pos + 1) / floor_pos, 1.0f))) : 1.0f;
  if (y < heads) {
    const long off = ((long)row * heads + y) * K_HD;
    const float qv = bf2f(q_raw[off + d]) * bf2f(q_scale[(long)y * K_HD + d]);
    const float qn = sqrt(wg_sum(qv * qv, scratch));
    const float qf = fmin(qk_clip / (qn + 1e-6f), 1.0f);
    const float qc = qv * qf;
    q_out[off + d] = is_global ? f2bf(rbf(qc) * tau) : f2bf(qc);
    const float rv = (d < K_REL) ? (bf2f(rel_raw[((long)row * heads + y) * K_REL + d]) *
                                    bf2f(rel_scale[(long)y * K_REL + d])) : 0.0f;
    const float rn = sqrt(wg_sum(rv * rv, scratch));
    if (d < K_REL) {
      const float rc = rv * fmin(rel_clip / (rn + 1e-6f), 1.0f);
      rel_out[((long)row * heads + y) * K_REL + d] = is_global ? f2bf(rbf(rc) * tau) : f2bf(rc);
    }
    return;
  }
  const int is_k = (y < heads + kv_heads);
  const int h = is_k ? (y - heads) : (y - heads - kv_heads);
  const long src_off = ((long)row * kv_heads + h) * K_HD;
  const float v = bf2f((is_k ? k_raw : v_raw)[src_off + d]);
  const float ss = wg_sum(v * v, scratch);
  const float f = is_k ? fmin(qk_clip / (sqrt(ss) + 1e-6f), 1.0f) : rsqrt(ss / (float)K_HD + eps);
  const long dst_off = ((long)h * ring + (pos % ring)) * K_HD;
  (is_k ? kc : vc)[dst_off + d] = f2bf(v * f);
}

// Grid: D1(rows * heads), Local: D1(256).
Q_WG(256) __kernel void ink2_rel_table(__global const ushort* rel, __global const ushort* proj,
                                       __global ushort* tab) {
  const long rh = (long)get_group_id(0);
  const int t = (int)get_local_id(0);
  float r[K_REL];
#pragma unroll
  for (int j = 0; j < K_REL; ++j) r[j] = bf2f(rel[rh * K_REL + j]);
  for (int d = t; d < K_EXTENT; d += 256) {
    float acc = 0.0f;
#pragma unroll
    for (int j = 0; j < K_REL; ++j) acc = fma(r[j], bf2f(proj[(long)j * K_EXTENT + d]), acc);
    tab[rh * K_EXTENT + d] = f2bf(acc);
  }
}

// Single-pass online-softmax GQA with relative bias table + sink + output sigmoid gate.
// Grid: D2(heads, rows), Local: D1(128) (8 SGs x 16 lanes, 8 dims/lane).
Q_SG16 Q_WG(128) __kernel void ink2_attend_dp(
    __global const ushort* q, __global const ushort* kc, __global const ushort* vc,
    __global const ushort* tab, __global const ushort* sink, __global const ushort* gate,
    __global const int* d_pos, __global ushort* out, int heads, int kv_heads, int ring, int window) {
  __local float qs[K_HD];
  __local float s_acc[8][K_HD];
  __local float s_mx[8], s_tot[8];
  const int h = (int)get_group_id(0), row = (int)get_group_id(1);
  const int t = (int)get_local_id(0), sg = (int)get_sub_group_id(), lane = (int)get_sub_group_local_id();
  const long rh = (long)row * heads + h;
  const int kvh = h / (heads / kv_heads);
  qs[t] = bf2f(q[rh * K_HD + t]);
  BARRIER();
  const int pos = d_pos[0] + row;
  const int lo = (window > 0 && pos + 1 > window) ? (pos + 1 - window) : 0;
  const int nkeys = pos - lo + 1;
  const float scale = 1.0f / sqrt(128.0f);
  const float8 q8 = vload8(lane, qs);
  __global const ushort* kb = kc + (long)kvh * ring * K_HD;
  __global const ushort* vb = vc + (long)kvh * ring * K_HD;
  __global const ushort* tr = tab + rh * K_EXTENT;

  float acc[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) acc[i] = 0.0f;
  float mx = -1e30f, tot = 0.0f;
  for (int k = sg; k < nkeys; k += 8) {
    const int kp = lo + k;
    const int dist = pos - kp;
    const long kv_off = (long)(kp % ring) * K_HD + lane * 8;
    const float8 k8 = ld8(kb + kv_off);
    float dot = sub_group_reduce_add(fma8(q8, k8, 0.0f));
    const float bias = (dist < K_EXTENT) ? bf2f(tr[dist]) : 0.0f;
    const float sc = dot * scale + bias;
    const float next = fmax(mx, sc);
    const float ow = (mx <= -1e29f) ? 0.0f : exp(mx - next);
    const float pw = exp(sc - next);
    tot = fma(tot, ow, pw);
    mx = next;
    const float8 v8 = ld8(vb + kv_off);
    acc[0] = fma(pw, v8.s0, acc[0] * ow); acc[1] = fma(pw, v8.s1, acc[1] * ow);
    acc[2] = fma(pw, v8.s2, acc[2] * ow); acc[3] = fma(pw, v8.s3, acc[3] * ow);
    acc[4] = fma(pw, v8.s4, acc[4] * ow); acc[5] = fma(pw, v8.s5, acc[5] * ow);
    acc[6] = fma(pw, v8.s6, acc[6] * ow); acc[7] = fma(pw, v8.s7, acc[7] * ow);
  }
  for (int i = 0; i < 8; ++i) s_acc[sg][lane * 8 + i] = acc[i];
  if (lane == 0) { s_mx[sg] = mx; s_tot[sg] = tot; }
  BARRIER();

  const float sk = bf2f(sink[rh]);
  float gm = sk;
  for (int w = 0; w < 8; ++w) gm = fmax(gm, s_mx[w]);
  float gsum = exp(sk - gm), gval = 0.0f;
  for (int w = 0; w < 8; ++w) {
    if (s_mx[w] <= -1e29f) continue;
    const float pw = exp(s_mx[w] - gm);
    gsum = fma(s_tot[w], pw, gsum);
    gval = fma(s_acc[w][t], pw, gval);
  }
  const float y = gval / gsum;
  const float gv = bf2f(gate[rh * K_HD + t]);
  const float gsig = 1.0f / (1.0f + exp(-gv));
  out[rh * K_HD + t] = f2bf(y * gsig);
}

// ================================================================================================
// 4. Router + ModelOpt NVFP4 MoE (128 experts, top_k=8, interleaved w13 gate/up + softcap SiLU)
// ================================================================================================
// Grid: D2(ceil_div(E, 8), rows), Local: D1(128).  FP32 sigmoid scores.
Q_SG16 Q_WG(128) __kernel void ink2_router_dot(__global const ushort* x, __global const ushort* w,
                                               __global float* scores, int E, int C) {
  const int e = (int)get_group_id(0) * 8 + (int)get_sub_group_id();
  if (e >= E) return;
  const int row = (int)get_group_id(1), lane = (int)get_sub_group_local_id();
  __global const ushort* xr = x + (long)row * C;
  __global const ushort* wr = w + (long)e * C;
  float acc = 0.0f;
  const int nch = C >> 3;
  for (int c = lane; c < nch; c += SG) acc = fma8(ld8(xr + c * 8), ld8(wr + c * 8), acc);
  const float s = sub_group_reduce_add(acc);
  if (lane == 0) scores[(long)row * E + e] = 1.0f / (1.0f + exp(-s));
}

// Grid: D1(rows), Local: D1(128).  Top-K of (scores + bias), ties -> lower id.
Q_SG16 Q_WG(128) __kernel void ink2_topk(__global const float* scores, __global const float* bias,
                                         __global int* pick, __global float* wts, int E, int K, float scale) {
  __local float bv[8], chosen[16];
  __local int bi[8], chosen_id[16];
  const long row = (long)get_group_id(0);
  const int t = (int)get_local_id(0), sg = (int)get_sub_group_id(), lane = (int)get_sub_group_local_id();
  float sel = (t < E) ? (scores[row * E + t] + bias[t]) : -1e30f;
  for (int k = 0; k < K; ++k) {
    float v = sel;
    int id = (t < E) ? t : 0x7fffffff;
    for (int o = 8; o > 0; o >>= 1) {
      const float ov = intel_sub_group_shuffle_xor(v, o);
      const int oi = intel_sub_group_shuffle_xor(id, o);
      if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
    }
    if (lane == 0) { bv[sg] = v; bi[sg] = id; }
    BARRIER();
    if (t == 0) {
      float m = bv[0];
      int mi = bi[0];
      for (int w = 1; w < 8; ++w) {
        if (bv[w] > m || (bv[w] == m && bi[w] < mi)) { m = bv[w]; mi = bi[w]; }
      }
      chosen_id[k] = mi;
      chosen[k] = scores[row * E + mi];
    }
    BARRIER();
    if (t == chosen_id[k]) sel = -1e30f;
    BARRIER();
  }
  if (t == 0) {
    float tot = 0.0f;
    for (int k = 0; k < K; ++k) tot += chosen[k];
    for (int k = 0; k < K; ++k) {
      pick[row * K + k] = chosen_id[k];
      wts[row * K + k] = (chosen[k] / (tot + 1e-20f)) * scale;
    }
  }
}

// ModelOpt NVFP4 W13 (interleaved even=gate, odd=up) + softcapped SiLU:
// 2 cols/SG (4 NVFP4 rows share 1 activation load), 0 SLM, 100% coalesced!
// Grid: D2(ceil_div(inter, 16), rows * top_k), Local: D1(128).
Q_SG16 Q_WG(128) __kernel void ink2_moe_nvfp4_w13(
    __global const ushort* x, __global const int* pick,
    __global const uchar* codes, __global const uchar* scales,
    __global const float* amax, __global const float* den,
    __global ushort* hbuf, int top_k, int hidden, int inter, int E, float gate_cap, float up_cap) {
  const int slot = (int)get_group_id(1), r = slot / top_k;
  const int e = pick[slot];
  const int c0 = (int)get_group_id(0) * 16 + (int)get_sub_group_id() * 2;
  if (c0 >= inter) return;
  const int has1 = (c0 + 1 < inter);
  const int lane = (int)get_sub_group_local_id();
  if (e < 0 || e >= E) {
    if (lane == 0) {
      hbuf[(long)slot * inter + c0] = 0;
      if (has1) hbuf[(long)slot * inter + c0 + 1] = 0;
    }
    return;
  }
  const long wrow = hidden >> 1, srow = hidden >> 4;
  const long rg0 = (long)e * (2 * inter) + 2 * c0;
  const long ru0 = rg0 + 1;
  const long rg1 = has1 ? (rg0 + 2) : rg0;
  const long ru1 = has1 ? (rg0 + 3) : ru0;
  __global const uint* gw0 = (__global const uint*)(codes + rg0 * wrow);
  __global const uint* uw0 = (__global const uint*)(codes + ru0 * wrow);
  __global const uint* gw1 = (__global const uint*)(codes + rg1 * wrow);
  __global const uint* uw1 = (__global const uint*)(codes + ru1 * wrow);
  __global const uchar* gs0 = scales + rg0 * srow;
  __global const uchar* us0 = scales + ru0 * srow;
  __global const uchar* gs1 = scales + rg1 * srow;
  __global const uchar* us1 = scales + ru1 * srow;
  __global const ushort* xr = x + (long)r * hidden;
  float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
  const int nch = hidden >> 5;
  for (int c = lane; c < nch; c += SG) {
    __global const ushort* xp = xr + c * 32;
    const float8 x0 = ld8(xp), x1 = ld8(xp + 8), x2 = ld8(xp + 16), x3 = ld8(xp + 24);
    ag0 = nvfp4_dot_x(vload4(c, gw0), gs0[2 * c], gs0[2 * c + 1], x0, x1, x2, x3, ag0);
    au0 = nvfp4_dot_x(vload4(c, uw0), us0[2 * c], us0[2 * c + 1], x0, x1, x2, x3, au0);
    if (has1) {
      ag1 = nvfp4_dot_x(vload4(c, gw1), gs1[2 * c], gs1[2 * c + 1], x0, x1, x2, x3, ag1);
      au1 = nvfp4_dot_x(vload4(c, uw1), us1[2 * c], us1[2 * c + 1], x0, x1, x2, x3, au1);
    }
  }
  const float outer = rbf(amax[e]) / rbf(den[0]);
  const float raw_g0 = rbf(sub_group_reduce_add(ag0) * outer);
  const float raw_u0 = rbf(sub_group_reduce_add(au0) * outer);
  const float raw_g1 = has1 ? rbf(sub_group_reduce_add(ag1) * outer) : 0.0f;
  const float raw_u1 = has1 ? rbf(sub_group_reduce_add(au1) * outer) : 0.0f;
  if (lane == 0) {
    const float g0 = gate_cap * tanh(raw_g0 / gate_cap);
    const float u0 = up_cap * tanh(raw_u0 / up_cap);
    hbuf[(long)slot * inter + c0] = f2bf((g0 / (1.0f + exp(-raw_g0))) * u0);
    if (has1) {
      const float g1 = gate_cap * tanh(raw_g1 / gate_cap);
      const float u1 = up_cap * tanh(raw_u1 / up_cap);
      hbuf[(long)slot * inter + c0 + 1] = f2bf((g1 / (1.0f + exp(-raw_g1))) * u1);
    }
  }
}

// ModelOpt NVFP4 W2 (down): 4 cols/SG (4 NVFP4 rows share 1 activation load), 0 SLM!
// Grid: D2(ceil_div(hidden, 32), rows * top_k), Local: D1(128).
Q_SG16 Q_WG(128) __kernel void ink2_moe_nvfp4_w2(
    __global const ushort* hbuf, __global const int* pick,
    __global const uchar* codes, __global const uchar* scales,
    __global const float* amax, __global const float* den,
    __global ushort* eout, int top_k, int hidden, int inter, int E) {
  const int slot = (int)get_group_id(1);
  const int e = pick[slot];
  const int c0 = (int)get_group_id(0) * 32 + (int)get_sub_group_id() * 4;
  if (c0 >= hidden) return;
  const int lane = (int)get_sub_group_local_id();
  if (e < 0 || e >= E) {
    if (lane == 0) {
      for (int k = 0; k < 4; ++k)
        if (c0 + k < hidden) eout[(long)slot * hidden + c0 + k] = 0;
    }
    return;
  }
  const long wrow = inter >> 1, srow = inter >> 4;
  const int h1 = (c0 + 1 < hidden), h2 = (c0 + 2 < hidden), h3 = (c0 + 3 < hidden);
  const long r0 = (long)e * hidden + c0;
  const long r1 = h1 ? (r0 + 1) : r0, r2 = h2 ? (r0 + 2) : r0, r3 = h3 ? (r0 + 3) : r0;
  __global const uint* dw0 = (__global const uint*)(codes + r0 * wrow);
  __global const uint* dw1 = (__global const uint*)(codes + r1 * wrow);
  __global const uint* dw2 = (__global const uint*)(codes + r2 * wrow);
  __global const uint* dw3 = (__global const uint*)(codes + r3 * wrow);
  __global const uchar* ds0 = scales + r0 * srow;
  __global const uchar* ds1 = scales + r1 * srow;
  __global const uchar* ds2 = scales + r2 * srow;
  __global const uchar* ds3 = scales + r3 * srow;
  __global const ushort* hr = hbuf + (long)slot * inter;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  const int nch = inter >> 5;
  for (int c = lane; c < nch; c += SG) {
    __global const ushort* hp = hr + c * 32;
    const float8 x0 = ld8(hp), x1 = ld8(hp + 8), x2 = ld8(hp + 16), x3 = ld8(hp + 24);
    a0 = nvfp4_dot_x(vload4(c, dw0), ds0[2 * c], ds0[2 * c + 1], x0, x1, x2, x3, a0);
    if (h1) a1 = nvfp4_dot_x(vload4(c, dw1), ds1[2 * c], ds1[2 * c + 1], x0, x1, x2, x3, a1);
    if (h2) a2 = nvfp4_dot_x(vload4(c, dw2), ds2[2 * c], ds2[2 * c + 1], x0, x1, x2, x3, a2);
    if (h3) a3 = nvfp4_dot_x(vload4(c, dw3), ds3[2 * c], ds3[2 * c + 1], x0, x1, x2, x3, a3);
  }
  const float outer = rbf(amax[e]) / rbf(den[0]);
  const float d0 = sub_group_reduce_add(a0) * outer;
  const float d1 = h1 ? (sub_group_reduce_add(a1) * outer) : 0.0f;
  const float d2 = h2 ? (sub_group_reduce_add(a2) * outer) : 0.0f;
  const float d3 = h3 ? (sub_group_reduce_add(a3) * outer) : 0.0f;
  if (lane == 0) {
    eout[(long)slot * hidden + c0] = f2bf(d0);
    if (h1) eout[(long)slot * hidden + c0 + 1] = f2bf(d1);
    if (h2) eout[(long)slot * hidden + c0 + 2] = f2bf(d2);
    if (h3) eout[(long)slot * hidden + c0 + 3] = f2bf(d3);
  }
}

// ModelOpt MXFP8 W13 (layers 20..23): 2 cols/SG, UE8M0 group-32 scale, softcapped SiLU.
// Grid: D2(ceil_div(inter, 16), rows * top_k), Local: D1(128).
Q_SG16 Q_WG(128) __kernel void ink2_moe_mxfp8_w13(
    __global const ushort* x, __global const int* pick,
    __global const uchar* codes, __global const uchar* scales,
    __global ushort* hbuf, int top_k, int hidden, int inter, int E, float gate_cap, float up_cap) {
  const int slot = (int)get_group_id(1), r = slot / top_k;
  const int e = pick[slot];
  const int c0 = (int)get_group_id(0) * 16 + (int)get_sub_group_id() * 2;
  if (c0 >= inter) return;
  const int has1 = (c0 + 1 < inter);
  const int lane = (int)get_sub_group_local_id();
  if (e < 0 || e >= E) {
    if (lane == 0) {
      hbuf[(long)slot * inter + c0] = 0;
      if (has1) hbuf[(long)slot * inter + c0 + 1] = 0;
    }
    return;
  }
  const long wrow = hidden, srow = hidden >> 5;
  const long rg0 = (long)e * (2 * inter) + 2 * c0;
  const long ru0 = rg0 + 1;
  const long rg1 = has1 ? (rg0 + 2) : rg0;
  const long ru1 = has1 ? (rg0 + 3) : ru0;
  __global const uint* gw0 = (__global const uint*)(codes + rg0 * wrow);
  __global const uint* uw0 = (__global const uint*)(codes + ru0 * wrow);
  __global const uint* gw1 = (__global const uint*)(codes + rg1 * wrow);
  __global const uint* uw1 = (__global const uint*)(codes + ru1 * wrow);
  __global const uchar* gs0 = scales + rg0 * srow;
  __global const uchar* us0 = scales + ru0 * srow;
  __global const uchar* gs1 = scales + rg1 * srow;
  __global const uchar* us1 = scales + ru1 * srow;
  __global const ushort* xr = x + (long)r * hidden;
  float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
  const int nch = hidden >> 5;
  for (int c = lane; c < nch; c += SG) {
    __global const ushort* xp = xr + c * 32;
    const float8 x0 = ld8(xp), x1 = ld8(xp + 8), x2 = ld8(xp + 16), x3 = ld8(xp + 24);
    ag0 = mxfp8_dot_x(vload4(2 * c, gw0), vload4(2 * c + 1, gw0), gs0[c], x0, x1, x2, x3, ag0);
    au0 = mxfp8_dot_x(vload4(2 * c, uw0), vload4(2 * c + 1, uw0), us0[c], x0, x1, x2, x3, au0);
    if (has1) {
      ag1 = mxfp8_dot_x(vload4(2 * c, gw1), vload4(2 * c + 1, gw1), gs1[c], x0, x1, x2, x3, ag1);
      au1 = mxfp8_dot_x(vload4(2 * c, uw1), vload4(2 * c + 1, uw1), us1[c], x0, x1, x2, x3, au1);
    }
  }
  const float raw_g0 = rbf(sub_group_reduce_add(ag0));
  const float raw_u0 = rbf(sub_group_reduce_add(au0));
  const float raw_g1 = has1 ? rbf(sub_group_reduce_add(ag1)) : 0.0f;
  const float raw_u1 = has1 ? rbf(sub_group_reduce_add(au1)) : 0.0f;
  if (lane == 0) {
    const float g0 = gate_cap * tanh(raw_g0 / gate_cap);
    const float u0 = up_cap * tanh(raw_u0 / up_cap);
    hbuf[(long)slot * inter + c0] = f2bf((g0 / (1.0f + exp(-raw_g0))) * u0);
    if (has1) {
      const float g1 = gate_cap * tanh(raw_g1 / gate_cap);
      const float u1 = up_cap * tanh(raw_u1 / up_cap);
      hbuf[(long)slot * inter + c0 + 1] = f2bf((g1 / (1.0f + exp(-raw_g1))) * u1);
    }
  }
}

// ModelOpt MXFP8 W2 (layers 20..23): 4 cols/SG, UE8M0 group-32 scale.
// Grid: D2(ceil_div(hidden, 32), rows * top_k), Local: D1(128).
Q_SG16 Q_WG(128) __kernel void ink2_moe_mxfp8_w2(
    __global const ushort* hbuf, __global const int* pick,
    __global const uchar* codes, __global const uchar* scales,
    __global ushort* eout, int top_k, int hidden, int inter, int E) {
  const int slot = (int)get_group_id(1);
  const int e = pick[slot];
  const int c0 = (int)get_group_id(0) * 32 + (int)get_sub_group_id() * 4;
  if (c0 >= hidden) return;
  const int lane = (int)get_sub_group_local_id();
  if (e < 0 || e >= E) {
    if (lane == 0) {
      for (int k = 0; k < 4; ++k)
        if (c0 + k < hidden) eout[(long)slot * hidden + c0 + k] = 0;
    }
    return;
  }
  const long wrow = inter, srow = inter >> 5;
  const int h1 = (c0 + 1 < hidden), h2 = (c0 + 2 < hidden), h3 = (c0 + 3 < hidden);
  const long r0 = (long)e * hidden + c0;
  const long r1 = h1 ? (r0 + 1) : r0, r2 = h2 ? (r0 + 2) : r0, r3 = h3 ? (r0 + 3) : r0;
  __global const uint* dw0 = (__global const uint*)(codes + r0 * wrow);
  __global const uint* dw1 = (__global const uint*)(codes + r1 * wrow);
  __global const uint* dw2 = (__global const uint*)(codes + r2 * wrow);
  __global const uint* dw3 = (__global const uint*)(codes + r3 * wrow);
  __global const uchar* ds0 = scales + r0 * srow;
  __global const uchar* ds1 = scales + r1 * srow;
  __global const uchar* ds2 = scales + r2 * srow;
  __global const uchar* ds3 = scales + r3 * srow;
  __global const ushort* hr = hbuf + (long)slot * inter;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  const int nch = inter >> 5;
  for (int c = lane; c < nch; c += SG) {
    __global const ushort* hp = hr + c * 32;
    const float8 x0 = ld8(hp), x1 = ld8(hp + 8), x2 = ld8(hp + 16), x3 = ld8(hp + 24);
    a0 = mxfp8_dot_x(vload4(2 * c, dw0), vload4(2 * c + 1, dw0), ds0[c], x0, x1, x2, x3, a0);
    if (h1) a1 = mxfp8_dot_x(vload4(2 * c, dw1), vload4(2 * c + 1, dw1), ds1[c], x0, x1, x2, x3, a1);
    if (h2) a2 = mxfp8_dot_x(vload4(2 * c, dw2), vload4(2 * c + 1, dw2), ds2[c], x0, x1, x2, x3, a2);
    if (h3) a3 = mxfp8_dot_x(vload4(2 * c, dw3), vload4(2 * c + 1, dw3), ds3[c], x0, x1, x2, x3, a3);
  }
  const float d0 = sub_group_reduce_add(a0);
  const float d1 = h1 ? sub_group_reduce_add(a1) : 0.0f;
  const float d2 = h2 ? sub_group_reduce_add(a2) : 0.0f;
  const float d3 = h3 ? sub_group_reduce_add(a3) : 0.0f;
  if (lane == 0) {
    eout[(long)slot * hidden + c0] = f2bf(d0);
    if (h1) eout[(long)slot * hidden + c0 + 1] = f2bf(d1);
    if (h2) eout[(long)slot * hidden + c0 + 2] = f2bf(d2);
    if (h3) eout[(long)slot * hidden + c0 + 3] = f2bf(d3);
  }
}

// Combine routed experts in ascending expert-ID order (matches modelopt.cu combine).
// Grid: D2(ceil_div(hidden, 128), rows), Local: D1(128).
Q_WG(128) __kernel void ink2_moe_combine(
    __global const int* pick, __global const float* wts, __global const ushort* eout,
    __global ushort* out, int rows, int hidden, int top_k, int E) {
  const int h = (int)get_global_id(0), r = (int)get_global_id(1);
  if (h >= hidden || r >= rows) return;
  float total = 0.0f;
  uint seen = 0u;
  for (int n = 0; n < top_k; ++n) {
    int best = -1, best_id = 0;
    for (int s = 0; s < top_k; ++s) {
      if (seen & (1u << s)) continue;
      const int ex = pick[r * top_k + s];
      if (ex < 0 || ex >= E) continue;
      if (best < 0 || ex < best_id) { best = s; best_id = ex; }
    }
    if (best < 0) break;
    seen |= (1u << best);
    const long pair = (long)r * top_k + best;
    total = total + wts[pair] * bf2f(eout[pair * hidden + h]);
  }
  out[(long)r * hidden + h] = f2bf(total);
}

// ================================================================================================
// 5. BF16 GEMV / Narrow GEMV / Xe2 XMX DPAS GEMM + Softcap + Top1 / TopM
// ================================================================================================
// 2 cols/SG BF16 GEMV (shared activation loads across 2 weight rows)
Q_SG16 Q_WG(128) __kernel void ink2_gemv_bf16_r1(__global const ushort* x, __global const ushort* w,
                                                 __global ushort* y, int n, int k) {
  const int c0 = (int)get_group_id(0) * 16 + (int)get_sub_group_id() * 2;
  if (c0 >= n) return;
  const int has1 = (c0 + 1 < n);
  const int lane = (int)get_sub_group_local_id();
  __global const ushort* w0 = w + (long)c0 * k;
  __global const ushort* w1 = has1 ? (w0 + k) : w0;
  float a0 = 0.0f, a1 = 0.0f;
  const int nch = k >> 3;
  for (int c = lane; c < nch; c += SG) {
    const float8 xv = ld8(x + c * 8);
    a0 = fma8(xv, ld8(w0 + c * 8), a0);
    if (has1) a1 = fma8(xv, ld8(w1 + c * 8), a1);
  }
  const float s0 = sub_group_reduce_add(a0);
  const float s1 = has1 ? sub_group_reduce_add(a1) : 0.0f;
  if (lane == 0) {
    y[c0] = f2bf(s0);
    if (has1) y[c0 + 1] = f2bf(s1);
  }
}

Q_SG16 Q_WG(128) __kernel void ink2_gemv_bf16_r1_f32(__global const ushort* x, __global const ushort* w,
                                                     __global float* y, int n, int k) {
  const int c0 = (int)get_group_id(0) * 16 + (int)get_sub_group_id() * 2;
  if (c0 >= n) return;
  const int has1 = (c0 + 1 < n);
  const int lane = (int)get_sub_group_local_id();
  __global const ushort* w0 = w + (long)c0 * k;
  __global const ushort* w1 = has1 ? (w0 + k) : w0;
  float a0 = 0.0f, a1 = 0.0f;
  const int nch = k >> 3;
  for (int c = lane; c < nch; c += SG) {
    const float8 xv = ld8(x + c * 8);
    a0 = fma8(xv, ld8(w0 + c * 8), a0);
    if (has1) a1 = fma8(xv, ld8(w1 + c * 8), a1);
  }
  const float s0 = sub_group_reduce_add(a0);
  const float s1 = has1 ? sub_group_reduce_add(a1) : 0.0f;
  if (lane == 0) {
    y[c0] = s0;
    if (has1) y[c0 + 1] = s1;
  }
}

Q_SG16 Q_WG(128) __kernel void ink2_gemv_bf16_narrow(__global const ushort* x, __global const ushort* w,
                                                     __global void* y, int rows, int n, int k, int out_bf16) {
  __local float scratch[8];
  const int col = (int)get_group_id(0), r = (int)get_group_id(1), tid = (int)get_local_id(0);
  if (col >= n || r >= rows) return;
  __global const ushort* xr = x + (long)r * k;
  __global const ushort* wr = w + (long)col * k;
  float acc = 0.0f;
  const int nch = k >> 3;
  for (int c = tid; c < nch; c += 128) acc = fma8(ld8(xr + c * 8), ld8(wr + c * 8), acc);
  const float s = wg_sum(acc, scratch);
  if (tid == 0) {
    if (out_bf16) ((__global ushort*)y)[(long)r * n + col] = f2bf(s);
    else ((__global float*)y)[(long)r * n + col] = s;
  }
}

Q_SG16 Q_WG(128) __kernel void ink2_gemv_bf16(__global const ushort* x, __global const ushort* w,
                                              __global void* y, int rows, int n, int k, int out_bf16) {
  const int col = (int)get_group_id(0) * 8 + (int)get_sub_group_id();
  if (col >= n) return;
  const int lane = (int)get_sub_group_local_id();
  __global const ushort* wr = w + (long)col * k;
  float acc[8];
#pragma unroll
  for (int r = 0; r < 8; ++r) acc[r] = 0.0f;
  const int nch = k >> 3;
  for (int c = lane; c < nch; c += SG) {
    const float8 wf = ld8(wr + c * 8);
#pragma unroll
    for (int r = 0; r < 8; ++r)
      if (r < rows) acc[r] = fma8(ld8(x + (long)r * k + c * 8), wf, acc[r]);
  }
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    const float s = sub_group_reduce_add(acc[r]);
    if (lane == 0 && r < rows) {
      if (out_bf16) ((__global ushort*)y)[(long)r * n + col] = f2bf(s);
      else ((__global float*)y)[(long)r * n + col] = s;
    }
  }
}

// Battlemage Xe2 XMX DPAS BF16 GEMM (BM=32, BN=64, BK=32, direct vload8 — 14.7 TFLOPS proven!)
// Grid: D2(ceil_div(n, 64), ceil_div(rows, 32)), Local: D1(128).  k % 32 == 0.
Q_SG16 Q_WG(128) __kernel void ink2_xmx_gemm_bf16(__global const ushort* x, __global const ushort* w,
                                                  __global ushort* y, int rows, int n, int k) {
  __local ushort sA[32][32];
  const int tid = (int)get_local_id(0);
  const int sg = (int)get_sub_group_id(), lane = (int)get_sub_group_local_id();
  const int sg_m = sg >> 2, sg_n = sg & 3;
  const int m0 = (int)get_group_id(1) * 32;
  const int col = (int)get_group_id(0) * 64 + sg_n * 16 + lane;
  const int col_s = min(col, n - 1);
  __global const uint* wr = (__global const uint*)(w + (long)col_s * k);
  float8 c0 = (float8)(0.0f), c1 = (float8)(0.0f);
  const int am = tid >> 2, ak = (tid & 3) * 8;
  const int gm = m0 + am;
  for (int k0 = 0; k0 < k; k0 += 32) {
    if (gm < rows) vstore8(vload8(0, x + (long)gm * k + k0 + ak), 0, &sA[am][ak]);
    else vstore8((ushort8)(0), 0, &sA[am][ak]);
    BARRIER();
    short8 a00, a10, a01, a11;
    const int mo = sg_m * 16;
    a00 = (short8)((short)sA[mo+0][lane], (short)sA[mo+1][lane], (short)sA[mo+2][lane], (short)sA[mo+3][lane],
                   (short)sA[mo+4][lane], (short)sA[mo+5][lane], (short)sA[mo+6][lane], (short)sA[mo+7][lane]);
    a10 = (short8)((short)sA[mo+8][lane], (short)sA[mo+9][lane], (short)sA[mo+10][lane], (short)sA[mo+11][lane],
                   (short)sA[mo+12][lane], (short)sA[mo+13][lane], (short)sA[mo+14][lane], (short)sA[mo+15][lane]);
    a01 = (short8)((short)sA[mo+0][16+lane], (short)sA[mo+1][16+lane], (short)sA[mo+2][16+lane], (short)sA[mo+3][16+lane],
                   (short)sA[mo+4][16+lane], (short)sA[mo+5][16+lane], (short)sA[mo+6][16+lane], (short)sA[mo+7][16+lane]);
    a11 = (short8)((short)sA[mo+8][16+lane], (short)sA[mo+9][16+lane], (short)sA[mo+10][16+lane], (short)sA[mo+11][16+lane],
                   (short)sA[mo+12][16+lane], (short)sA[mo+13][16+lane], (short)sA[mo+14][16+lane], (short)sA[mo+15][16+lane]);
    const int8 b0 = as_int8(vload8(0, wr + (k0 >> 1)));
    const int8 b1 = as_int8(vload8(0, wr + (k0 >> 1) + 8));
    c0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a00, b0, c0);
    c1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a10, b0, c1);
    c0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a01, b1, c0);
    c1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a11, b1, c1);
    BARRIER();
  }
  if (col < n) {
    const int mb = m0 + sg_m * 16;
    const float v0[8] = {c0.s0, c0.s1, c0.s2, c0.s3, c0.s4, c0.s5, c0.s6, c0.s7};
    const float v1[8] = {c1.s0, c1.s1, c1.s2, c1.s3, c1.s4, c1.s5, c1.s6, c1.s7};
    for (int i = 0; i < 8; ++i) {
      if (mb + i < rows) y[(long)(mb + i) * n + col] = f2bf(v0[i]);
      if (mb + 8 + i < rows) y[(long)(mb + 8 + i) * n + col] = f2bf(v1[i]);
    }
  }
}

// W8A16 quantization + fast 2-cols/SG unembed (610+ GB/s on B65)
Q_SG16 Q_WG(128) __kernel void ink2_quantize_w8a16(__global const ushort* w, __global char* q,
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

Q_SG16 Q_WG(128) __kernel void ink2_gemv_w8a16_r1_f32(__global const ushort* x, __global const uchar* w,
                                                      __global const float* row_scale, __global float* y,
                                                      int n, int k) {
  const int base_col = (int)get_group_id(0) * 16 + (int)get_sub_group_id() * 2;
  if (base_col >= n) return;
  const int lane = (int)get_sub_group_local_id();
  const int has1 = (base_col + 1 < n);
  __global const uint* w0 = (__global const uint*)(w + (long)base_col * k);
  __global const uint* w1 = has1 ? (__global const uint*)(w + (long)(base_col + 1) * k) : w0;
  float a0 = 0.0f, a1 = 0.0f;
  const int nch = k >> 4;
  for (int c = lane; c < nch; c += SG) {
    const float8 xa = ld8(x + c * 16);
    const float8 xb = ld8(x + c * 16 + 8);
    const uint4 v0 = vload4(c, w0);
    a0 = fma8(xb, convert_float8(as_char8((uint2)(v0.z, v0.w))),
              fma8(xa, convert_float8(as_char8((uint2)(v0.x, v0.y))), a0));
    if (has1) {
      const uint4 v1 = vload4(c, w1);
      a1 = fma8(xb, convert_float8(as_char8((uint2)(v1.z, v1.w))),
                fma8(xa, convert_float8(as_char8((uint2)(v1.x, v1.y))), a1));
    }
  }
  const float s0 = sub_group_reduce_add(a0);
  const float s1 = has1 ? sub_group_reduce_add(a1) : 0.0f;
  if (lane == 0) {
    y[base_col] = s0 * row_scale[base_col];
    if (has1) y[base_col + 1] = s1 * row_scale[base_col + 1];
  }
}

__kernel void ink2_softcap_bf16(__global float* x, long n, float cap) {
  const long i = (long)get_global_id(0);
  if (i < n) {
    const float v = rbf(x[i]);
    x[i] = tanh(v / cap) * cap;
  }
}

Q_SG16 Q_WG(512) __kernel void ink2_top1_f32(__global const float* x, __global int* out_id, int n) {
  __local float sv[32];
  __local int si[32];
  const int t = (int)get_local_id(0), sg = (int)get_sub_group_id(), lane = (int)get_sub_group_local_id();
  float bv = -1e30f;
  int bi = 0x7fffffff;
  for (int i = t; i < n; i += 512) {
    const float v = x[i];
    if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
  }
  for (int o = 8; o > 0; o >>= 1) {
    const float ov = intel_sub_group_shuffle_xor(bv, o);
    const int oi = intel_sub_group_shuffle_xor(bi, o);
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
  }
  if (lane == 0) { sv[sg] = bv; si[sg] = bi; }
  BARRIER();
  if (t == 0) {
    float m = sv[0];
    int mi = si[0];
    for (int w = 1; w < 32; ++w) {
      if (sv[w] > m || (sv[w] == m && si[w] < mi)) { m = sv[w]; mi = si[w]; }
    }
    out_id[0] = (mi == 0x7fffffff) ? 0 : mi;
  }
}
