/*---------------------------------------------------------------------------
   Copyright (c) 2026 The Raven authors. All rights reserved.
   SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*/

/* The factorisations' steps: cholesky, lu, qr and solve_triangular,
   batched, at float32, float64, complex64 and complex128 (kernels.h,
   Factorisations). factor.ml plans them, with the contraction's FMA
   kernels for their products.

   The steps are nx.cuda's and nx.amd's alike, in lib/gpu/la.h, which
   states their arithmetic. Here each reads its parameters' struct, whose
   fields bear la.h's names, and takes its place: a block a unit, its
   matrices or, with P > 1, its rows of one, and its shared memory. The
   row interchanges and the elementwise steps are nx.cuda's own. */

#include <math.h>
#include <stdint.h>

#include "names.h"
#include "cx.h"

namespace nx_factor {

#include "la.h"

/* Triangular solve leaf: column g of the launch is column g mod r of
   matrix g / r. */
template <typename T> __device__ void trsm(const la_trsm_params &p) {
  extern __shared__ __align__(16) uint8_t smem[];
  const int tid = threadIdx.x;
  const int64_t g = (int64_t)blockIdx.x * NX_LA_TRSM_THREADS + tid;
  if (g >= p.matrices * p.r) return;
  trsm_col<T>(p, g / p.r, g % p.r, (T *)smem, tid);
}

/* LU panel: with P = 1, G is 16 (a half-warp a matrix, several a block)
   or the block; with P > 1, a block holds a matrix's rows [q per,
   (q + 1) per). */
template <typename T> __device__ void lu_panel(const la_panel_params &p) {
  typedef R_of<T> R;
  extern __shared__ __align__(16) uint8_t smem[];
  const bool many = p.P > 1;
  Lu<T, la_panel_params> s{p};
  s.G = many ? blockDim.x : p.G;
  const int groups = blockDim.x / s.G, g = threadIdx.x / s.G;
  s.lane = threadIdx.x % s.G;
  const unsigned mask = s.G < 32 ? (((1u << s.G) - 1) << (threadIdx.x % 32 / s.G * s.G)) : 0xffffffffu;
  s.z = many ? blockIdx.x / p.P : (int64_t)blockIdx.x * groups + g;
  s.q = many ? blockIdx.x % p.P : 0;
  if (s.z >= p.matrices) return; /* a whole group: G = 16 groups end together */
  s.init();
  /* 64 candidates, 32 a step parity, then with P > 1 the pivot row; then
     the groups' tiles and positions, or at [spill]. */
  T *us = (T *)(smem + 64 * sizeof(Cand<R>));
  const int64_t head = (64 * sizeof(Cand<R>) + (many ? p.w * sizeof(T) : 0) + 15) / 16 * 16;
  uint8_t *base = p.in_smem ? smem + head + g * p.spill_bytes
                            : (uint8_t *)p.spill + (int64_t)blockIdx.x * p.spill_bytes;
  int64_t *pos = (int64_t *)(base + ((p.per * s.ldt * sizeof(T) + 15) / 16 * 16));
  lu_run(s, many, mask, blockDim.x, smem, 32 * sizeof(Cand<R>), us, (T *)base, pos);
}

/* Row interchanges */

/* A panel's interchanges on each matrix's columns outside the panel and
   on perm: rows c0 + t and pivots[c0 + t], t < steps, the only rows that
   moved, take the rows src_of names, all read before any is written.
   Column g of the launch is column g mod (cols + 1) of matrix g / (cols +
   1), the last being perm; cols = n − w, the columns left of the panel
   then right of it. */
#define GATHER_MOST 128 /* rows: 2 · the widest panel */

D void gather_words(const la_gather_params &p, int W) {
  const int64_t cols = p.n - p.w + 1;
  const int64_t g = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (g >= cols * p.matrices) return;
  const int64_t z = g / cols, c = g % cols;
  const int64_t mp = p.m - p.c0;
  const int64_t *piv = p.piv + z * p.spiv + p.c0;
  const int64_t *src_of = p.src_of + z * mp;
  const int t2 = (int)(2 * p.steps);
  if (c == cols - 1) {
    int64_t *perm = p.perm + z * p.sperm + p.c0, v[GATHER_MOST];
    for (int t = 0; t < t2; t++) {
      int64_t r = t < p.steps ? t : piv[t - p.steps] - p.c0;
      v[t] = perm[src_of[r]];
    }
    for (int t = 0; t < t2; t++) {
      int64_t r = t < p.steps ? t : piv[t - p.steps] - p.c0;
      perm[r] = v[t];
    }
    return;
  }
  /* The column's elements as W words of 4 bytes, a word at a time. */
  const int64_t col = c < p.c0 ? c : c + p.w;
  uint32_t *a = (uint32_t *)p.a + (z * p.sbat + p.c0 * p.lda + col) * W, v[GATHER_MOST];
  for (int w = 0; w < W; w++) {
    for (int t = 0; t < t2; t++) {
      int64_t r = t < p.steps ? t : piv[t - p.steps] - p.c0;
      v[t] = a[src_of[r] * p.lda * W + w];
    }
    for (int t = 0; t < t2; t++) {
      int64_t r = t < p.steps ? t : piv[t - p.steps] - p.c0;
      a[r * p.lda * W + w] = v[t];
    }
  }
}

/* One kernel of every format, its words a value by [fmt], so that
   gather_words is inlined once. */
template <typename T> __device__ void gather(const la_gather_params &p) {
  gather_words(p, p.fmt == NX_FMT_F32 ? 1 : p.fmt == NX_FMT_C128 ? 4 : 2);
}

/* The identity's rows: perm[g] = g mod m. */
template <typename T> __device__ void iota(const la_iota_params &p) {
  const int64_t g = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (g < p.total) p.perm[g] = g % p.m;
}

/* Words of one value: flags' zeros, T's zero blocks. */
template <typename T> __device__ void fill(const la_fill_params &p) {
  const int64_t g = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (g < p.count) p.x[g] = p.value;
}

/* Cholesky: G is 16 (a half-warp a matrix) or the block. */
template <typename T> __device__ void chol(const la_chol_params &p) {
  extern __shared__ __align__(16) uint8_t smem[];
  const int G = p.G, groups = blockDim.x / G;
  const int g = threadIdx.x / G, lane = threadIdx.x % G;
  const unsigned mask = G < 32 ? (((1u << G) - 1) << (threadIdx.x % 32 / G * G)) : 0xffffffffu;
  const int64_t z = (int64_t)blockIdx.x * groups + g;
  if (z >= p.matrices) return;
  chol_matrix<T>(p, z, (T *)smem + (int64_t)g * p.nb * p.ld, G, lane, mask);
}

template <typename T> __device__ void chol_finish(const la_chol_finish_params &p) {
  const int64_t nn = p.n * p.n;
  const int64_t g = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (g >= nn * p.matrices) return;
  const int64_t z = g / nn, e = g % nn;
  chol_finish_at<T>((T *)p.a + z * nn, p.fail[z], e, e / p.n, e % p.n, p.n, p.upper, p.tr);
}

/* Triangular solves' diagonal, then x NaN for a flagged matrix. */
template <typename R> NOINLINE void diag_zero_parts(const la_diag_params &p, int P) {
  const int64_t g = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (g >= p.n * p.matrices) return;
  diag_zero_at<R>((const R *)p.a, p.flag, g / p.n, g % p.n, p.sa, p.sd, P);
}

template <typename T> __device__ void diag_zero(const la_diag_params &p) {
  diag_zero_parts<R_of<T>>(p, real_of<T>::cplx ? 2 : 1);
}

template <typename R> NOINLINE void nan_where_parts(const la_diag_params &p, int P) {
  const int64_t g = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (g >= p.xn * p.matrices) return;
  nan_at<R>((R *)p.x, p.flag, g / p.xn, g % p.xn, p.sx, P);
}

template <typename T> __device__ void nan_where(const la_diag_params &p) {
  nan_where_parts<R_of<T>>(p, real_of<T>::cplx ? 2 : 1);
}

/* QR panel: with P = 1, G is 16 (a half-warp a matrix, several a block)
   or the block; with P > 1, a block holds a matrix's rows. Shared memory,
   a group: vals [most], tc [w], T [w²], the pairs [w (w − 1) / 2], M
   [w qc] where Q is stored; then, where they fit, the reductions' store,
   two of [nblocks · most] by parity, step j's rows of R and with P > 1
   the pairs, and the tile. */
template <typename T> __device__ void qr_panel(const la_qr_params &p) {
  extern __shared__ __align__(16) uint8_t smem[];
  const bool many = p.P > 1;
  const int G = many ? (int)blockDim.x : (int)p.G, groups = blockDim.x / G;
  const int g = threadIdx.x / G;
  Qr<T, la_qr_params> s{p};
  s.z = many ? blockIdx.x / p.P : (int64_t)blockIdx.x * groups + g;
  s.q = many ? blockIdx.x % p.P : 0;
  if (s.z >= p.matrices) return;
  s.G = G;
  s.lane = threadIdx.x % G;
  s.hmask = 0xffffu << (threadIdx.x % 32 / 16 * 16);
  s.init();
  const int64_t w = s.w, most = s.most, npair = w * (w - 1) / 2;
  const int64_t hdr = ((most + w + w * w + npair + (p.q ? w * p.qc : 0)) * sizeof(T) + 15) / 16 * 16;
  const int64_t parts = p.parts_in_smem ? p.parts_stride * sizeof(T) : 0;
  uint8_t *mine = smem + g * (hdr + parts + (p.in_smem ? p.spill_bytes : 0));
  s.vals = (T *)mine;
  s.tc = s.vals + most;
  s.ts = s.tc + w;
  T *gram = s.ts + w * w;
  s.parts = p.parts_in_smem ? (T *)(mine + hdr) : (T *)p.parts + s.z * p.parts_stride;
  s.tile = p.in_smem ? (T *)(mine + hdr + parts)
                     : (T *)((uint8_t *)p.spill + ((int64_t)blockIdx.x * groups + g) * p.spill_bytes);
  s.store = s.nblocks * most;
  s.drow = s.parts + 2 * s.store;
  qr_run(s, many, gram, gram + npair, s.drow + 2 * w);
}

/* QR's other steps */

/* QR's q and r, each element in turn. */
template <typename R> NOINLINE void qr_out_parts(const la_qr_out_params &p, int P) {
  const int64_t g = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const int64_t nq = p.m * p.qc, nr = p.qc * p.n;
  if (g >= (nq + nr) * p.matrices) return;
  const int64_t z = g / (nq + nr), e = g % (nq + nr);
  if (e < nq) {
    qr_q_at<R>((R *)p.q, z, e, e / p.qc, e % p.qc, nq, P);
    return;
  }
  qr_r_at<R>((R *)p.r, (const R *)p.f, z, e - nq, (e - nq) / p.n, (e - nq) % p.n, p.m, p.n, nr, P);
}

template <typename T> __device__ void qr_out(const la_qr_out_params &p) {
  qr_out_parts<R_of<T>>(p, real_of<T>::cplx ? 2 : 1);
}

/* Dense V of a panel, each element in turn. */
template <typename R> NOINLINE void dense_v_parts(const la_dense_params &p, int P) {
  const int64_t g = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const int64_t h = p.m - p.c0, nv = h * p.w;
  if (g >= nv * p.matrices) return;
  const int64_t z = g / nv, e = g % nv;
  dense_v_at<R>((R *)p.v, (const R *)p.f, z, e, e / p.w, e % p.w, p.m, p.n, p.c0, nv, P);
}

template <typename T> __device__ void dense_v(const la_dense_params &p) {
  dense_v_parts<R_of<T>>(p, real_of<T>::cplx ? 2 : 1);
}

} /* namespace nx_factor */

/* Entries */

#define LA_T_f32 float
#define LA_T_f64 double
#define LA_T_c64 cf
#define LA_T_c128 cd
#define LA_T_any float
#define LA_THREADS_trsm NX_LA_TRSM_THREADS
#define LA_THREADS_gather 128
#define LA_THREADS_lu_panel 256
#define LA_THREADS_chol 256
#define LA_THREADS_chol_finish 256
#define LA_THREADS_diag_zero 256
#define LA_THREADS_nan_where 256
#define LA_THREADS_qr_panel 256
#define LA_THREADS_qr_out 256
#define LA_THREADS_dense_v 256
#define LA_THREADS_iota 256
#define LA_THREADS_fill 256

#define LINALG(name, entry, params, fmt)                                      \
  extern "C" __global__ void __launch_bounds__(LA_THREADS_##entry)            \
      name(const __grid_constant__ la_##params##_params p) {                  \
    nx_factor::entry<LA_T_##fmt>(p);                                          \
  }

/* One entry for every format, by the parameters' [fmt]. */
#define LINALG_ANY(name, entry, params)                                       \
  extern "C" __global__ void __launch_bounds__(LA_THREADS_##entry)            \
      name(const __grid_constant__ la_##params##_params p) {                  \
    switch (p.fmt) {                                                          \
    case NX_FMT_F32: nx_factor::entry<LA_T_f32>(p); break;                    \
    case NX_FMT_F64: nx_factor::entry<LA_T_f64>(p); break;                    \
    case NX_FMT_C64: nx_factor::entry<LA_T_c64>(p); break;                    \
    default: nx_factor::entry<LA_T_c128>(p);                                  \
    }                                                                         \
  }
