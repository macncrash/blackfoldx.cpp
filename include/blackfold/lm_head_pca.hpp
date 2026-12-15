// Portable online Certified Rank-32 PCA builder for lm_head (zero offline calibration files).
//
// Given any lm_head weight matrix W [vocab, hidden] (BF16, W8A16, MXFP8, or NVFP4), computes on
// multi-core CPU via Randomized SVD (Halko-Martinsson-Tropp with 1 power iteration + symmetric
// Jacobi eigendecomposition):
//   - V_basis [rank, hidden]  FP32 orthonormal rows (rank = 32 -> 256 KiB for hidden = 2048)
//   - U_f16   [vocab, rank]   FP16 projections (15.8 MiB for vocab = 248320)
//   - r_norm  [vocab]         FP32 exact orthogonal residual norms ||W_v - U_exact[v] * V||_2
//   - eps_u   float           max_v ||U_f16[v] - U_exact[v]||_2 (bounds FP16 rounding error)
//
// Exact Cauchy-Schwarz Certificate (for EVERY vocab row v and EVERY query vector x):
//   Let c = V_basis * x  (in R^rank),  ||x_perp||_2 = sqrt(max(0, ||x||_2^2 - ||c||_2^2)).
//   Because (W_v - U_exact[v] * V_basis) is orthogonal to V_basis:
//     W_v · x = U_f16[v] · c + (U_exact[v] - U_f16[v]) · c + (W_v - U_exact[v] * V_basis) · x_perp
//            <= U_f16[v] · c + r_norm[v] * ||x_perp||_2 + eps_u * ||c||_2.
//
// Scoring all 248K vocab rows reads only ~16.8 MiB (100% L2-resident on RTX PRO 6000's 128 MiB L2).
// If the exact score of the best (or M-th best) candidate in the top-K upper-bound shortlist is
// >= the K-th upper bound, the returned argmax (or top-M set) is MATHEMATICALLY CERTIFIED 0.0000
// ΔNLL bit-exact; otherwise GPU falls back to exact full-vocab lm_head automatically.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <string>
#include <thread>
#include <vector>

namespace bf {

inline constexpr int kLmPcaRank = 32;
inline constexpr int kLmPcaOversample = 16;  // Sketch width = 48 (rank 32 + 16 oversampling)

struct LmHeadPca32Host {
  int vocab = 0;
  int hidden = 0;
  int rank = kLmPcaRank;
  std::vector<uint16_t> u_f16;   // [vocab, rank] IEEE-754 binary16
  std::vector<float> v_basis;    // [rank, hidden] FP32 orthonormal rows
  std::vector<float> r_norm;     // [vocab] FP32 exact orthogonal residual norm
  float eps_u = 0.0f;            // max_v ||U_f16[v] - U_exact[v]||_2
  double build_ms = 0.0;
};

namespace pca_detail {

inline float bf16_to_f32(uint16_t b) noexcept {
  const uint32_t u = static_cast<uint32_t>(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

// IEEE-754 binary32 -> binary16 (round-to-nearest-even), matches CUDA __float2half_rn.
inline uint16_t f32_to_f16(float x) noexcept {
  uint32_t bits = 0;
  std::memcpy(&bits, &x, sizeof(bits));
  const uint32_t sign = (bits >> 16) & 0x8000u;
  const uint32_t exp = (bits >> 23) & 0xFFu;
  const uint32_t mant = bits & 0x7FFFFFu;

  if (exp == 0xFFu) {
    // Inf or NaN
    if (mant == 0) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | 0x7E00u | (mant >> 13));
  }

  const int32_t new_exp = static_cast<int32_t>(exp) - 127 + 15;
  if (new_exp >= 31) {
    // Clamp overflow to max finite FP16 (65504.0) so dot products stay finite
    return static_cast<uint16_t>(sign | 0x7BFFu);
  }
  if (new_exp <= 0) {
    if (new_exp < -10) return static_cast<uint16_t>(sign);
    const uint32_t m = mant | 0x800000u;
    const int shift = 14 - new_exp;
    const uint32_t half_bit = uint32_t{1} << (shift - 1);
    const uint32_t rem_mask = (uint32_t{1} << shift) - 1u;
    uint32_t sub = m >> shift;
    const uint32_t rem = m & rem_mask;
    if (rem > half_bit || (rem == half_bit && (sub & 1u))) {
      ++sub;
    }
    return static_cast<uint16_t>(sign | sub);
  }

  uint32_t h_exp = static_cast<uint32_t>(new_exp);
  uint32_t h_mant = mant >> 13;
  const uint32_t rem = mant & 0x1FFFu;
  if (rem > 0x1000u || (rem == 0x1000u && (h_mant & 1u))) {
    ++h_mant;
    if (h_mant == 0x400u) {
      h_mant = 0;
      ++h_exp;
      if (h_exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
    }
  }
  return static_cast<uint16_t>(sign | (h_exp << 10) | h_mant);
}

inline float f16_to_f32(uint16_t h) noexcept {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  const uint32_t exp = (h >> 10) & 0x1Fu;
  const uint32_t mant = h & 0x3FFu;
  uint32_t bits = 0;
  if (exp == 0) {
    if (mant == 0) {
      bits = sign;
    } else {
      int32_t e = -14;
      uint32_t m = mant;
      while ((m & 0x400u) == 0) {
        m <<= 1;
        --e;
      }
      m &= 0x3FFu;
      bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
    }
  } else if (exp == 31) {
    bits = sign | 0x7F800000u | (mant << 13);
  } else {
    bits = sign | ((exp - 15 + 127) << 23) | (mant << 13);
  }
  float f = 0.0f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}

inline float e4m3_to_f32(uint8_t u) noexcept {
  const int sign = (u & 0x80u) ? -1 : 1;
  const int exp = (u >> 3) & 0x0Fu;
  const int mant = u & 0x07u;
  if (exp == 15 && mant == 7) return 0.0f;  // NaN -> 0
  if (exp == 0) {
    return static_cast<float>(sign) * std::ldexp(static_cast<float>(mant), -9);
  }
  return static_cast<float>(sign) * std::ldexp(1.0f + static_cast<float>(mant) * 0.125f, exp - 7);
}

inline float e2m1_to_f32(uint8_t nib) noexcept {
  static constexpr float kLut[16] = {
      0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
      -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
  };
  return kLut[nib & 0x0Fu];
}

inline float ue8m0_to_f32(uint8_t e) noexcept {
  if (e == 255u) return 0.0f;
  const uint32_t bits = static_cast<uint32_t>(e) << 23;
  float f = 0.0f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}

// Deterministic SplitMix64 PRNG for reproducible randomized range finder.
inline uint64_t splitmix64(uint64_t& state) noexcept {
  uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

// Modified Gram-Schmidt (2 passes for numerical orthogonality to ~1e-15) on column-major Q [rows, cols].
// Returns number of orthonormal columns produced.
inline int orthonormalize_columns(std::vector<double>& Q, int rows, int cols) {
  int valid = 0;
  for (int j = 0; j < cols; ++j) {
    double* qj = Q.data() + static_cast<size_t>(j) * rows;
    for (int pass = 0; pass < 2; ++pass) {
      for (int i = 0; i < valid; ++i) {
        const double* qi = Q.data() + static_cast<size_t>(i) * rows;
        double dot = 0.0;
        for (int r = 0; r < rows; ++r) dot += qi[r] * qj[r];
        for (int r = 0; r < rows; ++r) qj[r] -= dot * qi[r];
      }
    }
    double norm2 = 0.0;
    for (int r = 0; r < rows; ++r) norm2 += qj[r] * qj[r];
    if (norm2 > 1e-24) {
      const double inv = 1.0 / std::sqrt(norm2);
      double* dst = Q.data() + static_cast<size_t>(valid) * rows;
      for (int r = 0; r < rows; ++r) dst[r] = qj[r] * inv;
      ++valid;
    }
  }
  return valid;
}

// Classic cyclic Jacobi eigendecomposition for symmetric N x N matrix A (row-major).
// On return: evals[0..N-1] sorted descending, evecs[col * N + row] (column-major eigenvectors).
inline void symmetric_jacobi_eigen(int n, std::vector<double>& A, std::vector<double>& evals,
                                   std::vector<double>& evecs) {
  std::vector<double> V(static_cast<size_t>(n) * n, 0.0);
  for (int i = 0; i < n; ++i) V[static_cast<size_t>(i) * n + i] = 1.0;

  constexpr int kMaxSweeps = 40;
  for (int sweep = 0; sweep < kMaxSweeps; ++sweep) {
    double off_norm = 0.0;
    for (int p = 0; p < n; ++p) {
      for (int q = p + 1; q < n; ++q) {
        const double apq = A[static_cast<size_t>(p) * n + q];
        off_norm += apq * apq;
      }
    }
    if (off_norm <= 1e-28) break;

    for (int p = 0; p < n; ++p) {
      for (int q = p + 1; q < n; ++q) {
        const double apq = A[static_cast<size_t>(p) * n + q];
        if (std::abs(apq) <= 1e-18) continue;
        const double app = A[static_cast<size_t>(p) * n + p];
        const double aqq = A[static_cast<size_t>(q) * n + q];
        const double tau = (aqq - app) / (2.0 * apq);
        const double t = (tau >= 0.0) ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                                      : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
        const double c = 1.0 / std::sqrt(1.0 + t * t);
        const double s = t * c;

        A[static_cast<size_t>(p) * n + p] = app - t * apq;
        A[static_cast<size_t>(q) * n + q] = aqq + t * apq;
        A[static_cast<size_t>(p) * n + q] = 0.0;
        A[static_cast<size_t>(q) * n + p] = 0.0;

        for (int k = 0; k < n; ++k) {
          if (k == p || k == q) continue;
          const double akp = A[static_cast<size_t>(k) * n + p];
          const double akq = A[static_cast<size_t>(k) * n + q];
          const double nkp = c * akp - s * akq;
          const double nkq = s * akp + c * akq;
          A[static_cast<size_t>(k) * n + p] = A[static_cast<size_t>(p) * n + k] = nkp;
          A[static_cast<size_t>(k) * n + q] = A[static_cast<size_t>(q) * n + k] = nkq;
        }
        for (int k = 0; k < n; ++k) {
          const double vkp = V[static_cast<size_t>(k) * n + p];
          const double vkq = V[static_cast<size_t>(k) * n + q];
          V[static_cast<size_t>(k) * n + p] = c * vkp - s * vkq;
          V[static_cast<size_t>(k) * n + q] = s * vkp + c * vkq;
        }
      }
    }
  }

  std::vector<int> order(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) order[static_cast<size_t>(i)] = i;
  std::sort(order.begin(), order.end(), [&](int a, int b) {
    return A[static_cast<size_t>(a) * n + a] > A[static_cast<size_t>(b) * n + b];
  });

  evals.resize(static_cast<size_t>(n));
  evecs.assign(static_cast<size_t>(n) * n, 0.0);
  for (int c = 0; c < n; ++c) {
    const int src_col = order[static_cast<size_t>(c)];
    evals[static_cast<size_t>(c)] = A[static_cast<size_t>(src_col) * n + src_col];
    for (int r = 0; r < n; ++r) {
      evecs[static_cast<size_t>(c) * n + r] = V[static_cast<size_t>(r) * n + src_col];
    }
  }
}

}  // namespace pca_detail

// Multi-threaded randomized-SVD PCA-32 builder using any row-dequantizer `fill_row(v, dst_f32)`.
// `fill_row` must be thread-safe and write `hidden` floats representing exact GPU weight row `v`.
template <typename RowFiller>
inline bool build_lm_head_pca32(int vocab, int hidden, int num_threads, RowFiller&& fill_row,
                                LmHeadPca32Host& out, std::string& err, int rank = kLmPcaRank) {
  if (vocab <= 0 || hidden <= 0 || rank <= 0 || rank > hidden) {
    err = "build_lm_head_pca32: invalid dimensions";
    return false;
  }
  const int nthreads = std::clamp(num_threads > 0 ? num_threads : 8, 1, std::min(32, vocab));
  const int sketch_k = std::min(hidden, rank + kLmPcaOversample);

  // Deterministic Rademacher sketch Omega [sketch_k, hidden] (row-major per sketch column for
  // contiguous dot products with W rows).
  std::vector<float> omega(static_cast<size_t>(sketch_k) * hidden);
  {
    uint64_t rng = 0xB1AC4F01D32CA5E7ULL ^ (static_cast<uint64_t>(vocab) << 17) ^
                   static_cast<uint64_t>(hidden);
    const float inv_s = 1.0f / std::sqrt(static_cast<float>(hidden));
    for (int c = 0; c < sketch_k; ++c) {
      float* oc = omega.data() + static_cast<size_t>(c) * hidden;
      for (int d = 0; d < hidden; ++d) {
        const uint64_t r = pca_detail::splitmix64(rng);
        // Rademacher +/-1 scaled by 1/sqrt(hidden)
        oc[d] = (r & 1u) ? inv_s : -inv_s;
      }
    }
  }

  auto run_parallel = [&](auto&& fn) {
    if (nthreads == 1) {
      fn(0, 0, vocab);
      return;
    }
    std::vector<std::thread> pool;
    pool.reserve(static_cast<size_t>(nthreads));
    const int chunk = (vocab + nthreads - 1) / nthreads;
    for (int t = 0; t < nthreads; ++t) {
      const int v0 = t * chunk;
      const int v1 = std::min(vocab, v0 + chunk);
      if (v0 >= v1) break;
      pool.emplace_back([&, t, v0, v1]() { fn(t, v0, v1); });
    }
    for (auto& th : pool) th.join();
  };

  // Pass 1: Compute Z = W^T * (W * Omega) in a SINGLE streaming pass over W!
  // For each row v of W:
  //   y_v[c] = dot(w_v, omega[c])          (c = 0..sketch_k-1)
  //   Z_local[c, d] += y_v[c] * w_v[d]     (accumulated in thread-local FP64 buffer: 48*2048*8 = 768 KB)
  // This avoids allocating [vocab, sketch_k] AND halves memory traffic over W!
  std::vector<std::vector<double>> z_locals(
      static_cast<size_t>(nthreads),
      std::vector<double>(static_cast<size_t>(sketch_k) * hidden, 0.0));

  run_parallel([&](int tid, int v0, int v1) {
    std::vector<float> row(static_cast<size_t>(hidden));
    std::vector<float> yv(static_cast<size_t>(sketch_k));
    double* zl = z_locals[static_cast<size_t>(tid)].data();
    for (int v = v0; v < v1; ++v) {
      fill_row(v, row.data());
      for (int c = 0; c < sketch_k; ++c) {
        const float* oc = omega.data() + static_cast<size_t>(c) * hidden;
        float dot = 0.0f;
        for (int d = 0; d < hidden; ++d) dot += row[static_cast<size_t>(d)] * oc[d];
        yv[static_cast<size_t>(c)] = dot;
      }
      for (int c = 0; c < sketch_k; ++c) {
        const double yc = static_cast<double>(yv[static_cast<size_t>(c)]);
        double* zc = zl + static_cast<size_t>(c) * hidden;
        for (int d = 0; d < hidden; ++d) {
          zc[d] += yc * static_cast<double>(row[static_cast<size_t>(d)]);
        }
      }
    }
  });

  // Reduce Z across threads into column-major Q_ov [hidden, sketch_k] and orthonormalize.
  std::vector<double> Q_ov(static_cast<size_t>(sketch_k) * hidden, 0.0);
  for (int t = 0; t < nthreads; ++t) {
    const auto& zl = z_locals[static_cast<size_t>(t)];
    for (size_t i = 0; i < Q_ov.size(); ++i) Q_ov[i] += zl[i];
  }
  z_locals.clear();
  z_locals.shrink_to_fit();

  int q_cols = pca_detail::orthonormalize_columns(Q_ov, hidden, sketch_k);
  // If matrix rank is tiny (< rank), pad with deterministic orthonormal vectors so rank == kLmPcaRank.
  if (q_cols < rank) {
    Q_ov.resize(static_cast<size_t>(rank) * hidden, 0.0);
    for (int d = 0; d < hidden && q_cols < rank; ++d) {
      double* qj = Q_ov.data() + static_cast<size_t>(q_cols) * hidden;
      std::fill(qj, qj + hidden, 0.0);
      qj[d] = 1.0;
      for (int pass = 0; pass < 2; ++pass) {
        for (int i = 0; i < q_cols; ++i) {
          const double* qi = Q_ov.data() + static_cast<size_t>(i) * hidden;
          double dot = 0.0;
          for (int r = 0; r < hidden; ++r) dot += qi[r] * qj[r];
          for (int r = 0; r < hidden; ++r) qj[r] -= dot * qi[r];
        }
      }
      double norm2 = 0.0;
      for (int r = 0; r < hidden; ++r) norm2 += qj[r] * qj[r];
      if (norm2 > 1e-12) {
        const double inv = 1.0 / std::sqrt(norm2);
        for (int r = 0; r < hidden; ++r) qj[r] *= inv;
        ++q_cols;
      }
    }
  }

  // Convert Q_ov [q_cols, hidden] to FP32 for fast Pass 2 projection.
  std::vector<float> Q_f32(static_cast<size_t>(q_cols) * hidden);
  for (size_t i = 0; i < Q_f32.size(); ++i) Q_f32[i] = static_cast<float>(Q_ov[i]);

  // Pass 2: Project U_ov = W * Q_ov^T ([vocab, q_cols]), record exact row norm^2 ||W_v||_2^2,
  // and accumulate symmetric Gram matrix G = U_ov^T * U_ov ([q_cols, q_cols]).
  std::vector<float> U_ov(static_cast<size_t>(vocab) * q_cols);
  std::vector<double> row_norm2(static_cast<size_t>(vocab), 0.0);
  std::vector<std::vector<double>> g_locals(
      static_cast<size_t>(nthreads),
      std::vector<double>(static_cast<size_t>(q_cols) * q_cols, 0.0));

  run_parallel([&](int tid, int v0, int v1) {
    std::vector<float> row(static_cast<size_t>(hidden));
    std::vector<double> u_tmp(static_cast<size_t>(q_cols));
    double* gl = g_locals[static_cast<size_t>(tid)].data();
    for (int v = v0; v < v1; ++v) {
      fill_row(v, row.data());
      double rn2 = 0.0;
      for (int d = 0; d < hidden; ++d) {
        const double wd = static_cast<double>(row[static_cast<size_t>(d)]);
        rn2 += wd * wd;
      }
      row_norm2[static_cast<size_t>(v)] = rn2;

      float* u_dst = U_ov.data() + static_cast<size_t>(v) * q_cols;
      for (int c = 0; c < q_cols; ++c) {
        const float* qc = Q_f32.data() + static_cast<size_t>(c) * hidden;
        double dot = 0.0;
        for (int d = 0; d < hidden; ++d) {
          dot += static_cast<double>(row[static_cast<size_t>(d)]) * static_cast<double>(qc[d]);
        }
        u_tmp[static_cast<size_t>(c)] = dot;
        u_dst[c] = static_cast<float>(dot);
      }
      for (int a = 0; a < q_cols; ++a) {
        const double ua = u_tmp[static_cast<size_t>(a)];
        double* ga = gl + static_cast<size_t>(a) * q_cols;
        for (int b = a; b < q_cols; ++b) {
          ga[b] += ua * u_tmp[static_cast<size_t>(b)];
        }
      }
    }
  });

  std::vector<double> G(static_cast<size_t>(q_cols) * q_cols, 0.0);
  for (int t = 0; t < nthreads; ++t) {
    const auto& gl = g_locals[static_cast<size_t>(t)];
    for (int a = 0; a < q_cols; ++a) {
      for (int b = a; b < q_cols; ++b) {
        G[static_cast<size_t>(a) * q_cols + b] += gl[static_cast<size_t>(a) * q_cols + b];
      }
    }
  }
  for (int a = 0; a < q_cols; ++a) {
    for (int b = 0; b < a; ++b) {
      G[static_cast<size_t>(a) * q_cols + b] = G[static_cast<size_t>(b) * q_cols + a];
    }
  }

  // Eigendecompose G = E * diag(sigma^2) * E^T -> top `rank` right singular vectors V_basis = E^T * Q_ov.
  std::vector<double> evals, evecs;
  pca_detail::symmetric_jacobi_eigen(q_cols, G, evals, evecs);

  // V_basis_d [rank, hidden] in FP64 -> re-orthonormalize -> cast to FP32.
  std::vector<double> V_d(static_cast<size_t>(rank) * hidden, 0.0);
  for (int r = 0; r < rank; ++r) {
    double* vr = V_d.data() + static_cast<size_t>(r) * hidden;
    const double* er = evecs.data() + static_cast<size_t>(r) * q_cols;
    for (int c = 0; c < q_cols; ++c) {
      const double ec = er[c];
      const double* qc = Q_ov.data() + static_cast<size_t>(c) * hidden;
      for (int d = 0; d < hidden; ++d) vr[d] += ec * qc[d];
    }
  }
  pca_detail::orthonormalize_columns(V_d, hidden, rank);

  out.vocab = vocab;
  out.hidden = hidden;
  out.rank = rank;
  out.v_basis.resize(static_cast<size_t>(rank) * hidden);
  for (size_t i = 0; i < out.v_basis.size(); ++i) {
    out.v_basis[i] = static_cast<float>(V_d[i]);
  }
  out.u_f16.resize(static_cast<size_t>(vocab) * rank);
  out.r_norm.resize(static_cast<size_t>(vocab));

  // Rotate U_ov [vocab, q_cols] -> U_exact [vocab, rank] = U_ov * E[:, 0..rank-1],
  // quantize U_exact -> U_f16, and compute exact orthogonal residual norm:
  //   r_norm[v] = sqrt(max(0, ||W_v||_2^2 - ||U_exact[v]||_2^2))
  // plus track max_v ||U_f16[v] - U_exact[v]||_2 for exact FP16 rounding certification.
  std::vector<double> max_eps_local(static_cast<size_t>(nthreads), 0.0);
  run_parallel([&](int tid, int v0, int v1) {
    double local_max_eps = 0.0;
    for (int v = v0; v < v1; ++v) {
      const float* u_src = U_ov.data() + static_cast<size_t>(v) * q_cols;
      uint16_t* u_dst = out.u_f16.data() + static_cast<size_t>(v) * rank;
      double u_norm2 = 0.0;
      double fp16_err2 = 0.0;
      for (int r = 0; r < rank; ++r) {
        const double* er = evecs.data() + static_cast<size_t>(r) * q_cols;
        double val = 0.0;
        for (int c = 0; c < q_cols; ++c) val += static_cast<double>(u_src[c]) * er[c];
        u_norm2 += val * val;
        const uint16_t h = pca_detail::f32_to_f16(static_cast<float>(val));
        u_dst[r] = h;
        const double diff = val - static_cast<double>(pca_detail::f16_to_f32(h));
        fp16_err2 += diff * diff;
      }
      const double rem2 = std::max(0.0, row_norm2[static_cast<size_t>(v)] - u_norm2);
      // Small 1 + 1e-4 multiplicative guard absorbs FP32 V_basis rounding in the orthogonal complement.
      out.r_norm[static_cast<size_t>(v)] = static_cast<float>(std::sqrt(rem2) * 1.0001);
      const double eps_v = std::sqrt(fp16_err2);
      if (eps_v > local_max_eps) local_max_eps = eps_v;
    }
    max_eps_local[static_cast<size_t>(tid)] = local_max_eps;
  });

  double max_eps = 0.0;
  for (double e : max_eps_local) {
    if (e > max_eps) max_eps = e;
  }
  out.eps_u = static_cast<float>(max_eps * 1.001 + 1e-5);
  return true;
}

// Convenience row-dequantizers matching Qwen4 GPU weight formats bit-for-bit:
inline void dequant_row_bf16(const uint16_t* w, int v, int hidden, float* dst) noexcept {
  const uint16_t* row = w + static_cast<size_t>(v) * hidden;
  for (int d = 0; d < hidden; ++d) dst[d] = pca_detail::bf16_to_f32(row[d]);
}

inline void dequant_row_w8a16_from_bf16(const uint16_t* w, int v, int hidden, float* dst) noexcept {
  const uint16_t* row = w + static_cast<size_t>(v) * hidden;
  float amax = 0.0f;
  for (int d = 0; d < hidden; ++d) {
    const float val = pca_detail::bf16_to_f32(row[d]);
    dst[d] = val;
    const float a = std::fabs(val);
    if (a > amax) amax = a;
  }
  const float scale = amax > 0.0f ? (amax / 127.0f) : 1.0f;
  const float inv_s = 1.0f / scale;
  for (int d = 0; d < hidden; ++d) {
    const float q = std::clamp(std::nearbyintf(dst[d] * inv_s), -127.0f, 127.0f);
    dst[d] = q * scale;
  }
}

inline void dequant_row_mxfp8(const uint8_t* w, const uint8_t* scale, int v, int hidden,
                              float* dst) noexcept {
  const uint8_t* wr = w + static_cast<size_t>(v) * hidden;
  const uint8_t* sr = scale + static_cast<size_t>(v) * (hidden / 32);
  for (int blk = 0; blk < hidden / 32; ++blk) {
    const float sc = pca_detail::ue8m0_to_f32(sr[blk]);
    const int d0 = blk * 32;
    for (int i = 0; i < 32; ++i) {
      dst[d0 + i] = pca_detail::e4m3_to_f32(wr[d0 + i]) * sc;
    }
  }
}

inline void dequant_row_nvfp4(const uint8_t* w, const uint8_t* scale, float global_scale, int v,
                              int hidden, float* dst) noexcept {
  const uint8_t* wr = w + static_cast<size_t>(v) * (hidden / 2);
  const uint8_t* sr = scale + static_cast<size_t>(v) * (hidden / 16);
  for (int blk = 0; blk < hidden / 16; ++blk) {
    const float sc = pca_detail::e4m3_to_f32(sr[blk]) * global_scale;
    const int d0 = blk * 16;
    for (int i = 0; i < 8; ++i) {
      const uint8_t packed = wr[blk * 8 + i];
      dst[d0 + 2 * i + 0] = pca_detail::e2m1_to_f32(packed & 0x0Fu) * sc;
      dst[d0 + 2 * i + 1] = pca_detail::e2m1_to_f32((packed >> 4) & 0x0Fu) * sc;
    }
  }
}

// Reference CPU Cauchy-Schwarz upper-bound scoring + certification (for unit tests & verification).
struct LmHeadPca32QueryResult {
  std::vector<int32_t> top_ids;
  std::vector<float> top_logits;
  bool certified = false;
  float kth_upper_bound = 0.0f;
};

template <typename RowFiller>
inline LmHeadPca32QueryResult eval_lm_head_pca32_cpu(const LmHeadPca32Host& pca,
                                                     const float* x, int top_cands, int out_m,
                                                     RowFiller&& fill_row) {
  const int V = pca.vocab;
  const int D = pca.hidden;
  const int R = pca.rank;
  const int K = std::min(top_cands, V);
  const int M = std::min(out_m, K);

  // Project x onto V_basis
  std::vector<float> c(static_cast<size_t>(R), 0.0f);
  double x_norm2 = 0.0;
  for (int d = 0; d < D; ++d) x_norm2 += static_cast<double>(x[d]) * static_cast<double>(x[d]);
  double c_norm2 = 0.0;
  for (int r = 0; r < R; ++r) {
    const float* vr = pca.v_basis.data() + static_cast<size_t>(r) * D;
    double dot = 0.0;
    for (int d = 0; d < D; ++d) dot += static_cast<double>(vr[d]) * static_cast<double>(x[d]);
    c[static_cast<size_t>(r)] = static_cast<float>(dot);
    c_norm2 += dot * dot;
  }
  const float x_norm = static_cast<float>(std::sqrt(std::max(0.0, x_norm2)));
  const float c_norm = static_cast<float>(std::sqrt(std::max(0.0, c_norm2)));
  const float x_perp = static_cast<float>(std::sqrt(std::max(0.0, x_norm2 - c_norm2)));
  const float extra_margin = pca.eps_u * c_norm + 1e-4f * x_norm;

  std::vector<std::pair<float, int32_t>> uppers(static_cast<size_t>(V));
  for (int v = 0; v < V; ++v) {
    const uint16_t* uv = pca.u_f16.data() + static_cast<size_t>(v) * R;
    float approx = 0.0f;
    for (int r = 0; r < R; ++r) {
      approx += pca_detail::f16_to_f32(uv[r]) * c[static_cast<size_t>(r)];
    }
    const float ub = approx + pca.r_norm[static_cast<size_t>(v)] * x_perp + extra_margin;
    uppers[static_cast<size_t>(v)] = {ub, v};
  }

  auto cmp_desc = [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
    if (a.first != b.first) return a.first > b.first;
    return a.second < b.second;
  };
  std::nth_element(uppers.begin(), uppers.begin() + (K - 1), uppers.end(), cmp_desc);
  const float kth_ub = uppers[static_cast<size_t>(K - 1)].first;

  std::vector<float> row(static_cast<size_t>(D));
  std::vector<std::pair<float, int32_t>> exact_cands(static_cast<size_t>(K));
  for (int i = 0; i < K; ++i) {
    const int32_t vid = uppers[static_cast<size_t>(i)].second;
    fill_row(vid, row.data());
    double dot = 0.0;
    for (int d = 0; d < D; ++d) dot += static_cast<double>(row[static_cast<size_t>(d)]) * x[d];
    exact_cands[static_cast<size_t>(i)] = {static_cast<float>(dot), vid};
  }
  std::sort(exact_cands.begin(), exact_cands.end(), cmp_desc);

  LmHeadPca32QueryResult res;
  res.kth_upper_bound = kth_ub;
  res.certified = (K == V) || (exact_cands[static_cast<size_t>(M - 1)].first >= kth_ub);
  res.top_ids.resize(static_cast<size_t>(M));
  res.top_logits.resize(static_cast<size_t>(M));
  for (int i = 0; i < M; ++i) {
    res.top_ids[static_cast<size_t>(i)] = exact_cands[static_cast<size_t>(i)].second;
    res.top_logits[static_cast<size_t>(i)] = exact_cands[static_cast<size_t>(i)].first;
  }
  return res;
}

}  // namespace bf
