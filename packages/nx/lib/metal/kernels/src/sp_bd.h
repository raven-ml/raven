/*---------------------------------------------------------------------------
   Copyright (c) 2026 The Raven authors. All rights reserved.
   SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*/

/* svd past the small path. S, a or aᵀ where a is wide, is M x K with
   M >= K: its transpose alone, so that no result is conjugated. Where
   M > K, S = Q R first (factor.metal's), and R takes S's place: every
   later step works on K x K matrices.

   K <= NX_SP_JACOBI: R's svd is sp_jacobi.h's. Past it, the K x K matrix
   g is reduced to g = Q B Pᴴ, B real upper bidiagonal, by Householder
   reflectors from both sides (xGEBD2), each a few launches over every
   matrix: the reflector (one group a matrix), its product with the
   trailing matrix (a group a column, or a thread a row), the rank-one
   update (a thread an element). B's singular values come by bisection on
   the Golub-Kahan matrix (sp_stedc.h's tri_bisect), the symmetric
   tridiagonal of zero diagonal whose eigenvalues are ±σ.

   g is column-major, element (i, j) at g[i + j M]. A matrix's workspace
   lies at the byte offsets its layout gives (bd_layout), which the host
   lays out for the call's format. A launch splits by its units, from
   [first] to [count] − 1, the bits not.

   The reduction follows nx.amd's sp_bd.h. */

#ifndef NX_METAL_SP_BD_H
#define NX_METAL_SP_BD_H

#include "sp_block.h"

/* A large svd's workspace layout: the bytes of a matrix's workspace and
   the byte offsets of its arrays in them. */
struct bd_layout {
  long per, g, wv, tauq, taup, d, e;
};

namespace sp {

template <class T> struct bd_ws {
  device T *g, *wv, *tauq, *taup;
  device float *d, *e;
};

/* The views of matrix [b]'s workspace. */
template <class T>
static inline bd_ws<T> bd_of(device uchar *base, long b,
                             constant bd_layout &l) {
  bd_ws<T> ws;
  device uchar *p = base + ulong(b) * ulong(l.per);
  ws.g = (device T *)(p + l.g);
  ws.wv = (device T *)(p + l.wv);
  ws.tauq = (device T *)(p + l.tauq);
  ws.taup = (device T *)(p + l.taup);
  ws.d = (device float *)(p + l.d);
  ws.e = (device float *)(p + l.e);
  return ws;
}

#define G(i, j) ws.g[(ulong)(i) + (ulong)(j) * M]

/* A thread an element: [q] over the launch's elements. */
#define ELEMENTS(q)                                                           \
  for (long q = first + gx * g.nthr + g.tid; q < count; q += ngx * g.nthr)

/* Stage: S from a (m x n, row-major, read flushed), scaled by the power
   of 2 that brings its largest part into [1, 2), so that no norm of a
   column overflows; 0 and flagged where a is not finite. Element (i, j)
   of matrix b lands at x[b sb + i rs + j cs]. [st] holds NX_SP_ST_WORDS a
   matrix. Three phases over the units from [first] to [count] − 1: 0
   clears a matrix's scan words, a thread a matrix; 1 scans a run of
   NX_SP_SCAN_RUN of a's floats for one that is not finite and for the
   largest magnitude, a thread a run (matrix, run); 2 stages an element, a
   thread an element (matrix, element), element 0 writing the flag and the
   exponent. A maximum and a flag do not depend on the order the runs
   reach them. [du] and [dk] are the divisor words of a phase's units a
   matrix and of K. */
static inline void bd_stage(grp g, long gx, long ngx, device const float *a,
                            device float *x, device int *stp, long m, long n,
                            long sb, long rs, long cs, int P, int phase,
                            ulong du, ulong dk, long first, long count) {
  const long K = metal::min(m, n);
  const ulong mn = ulong(m) * n;
  const long runs = long((mn * P + NX_SP_SCAN_RUN - 1) / NX_SP_SCAN_RUN);
  const bool small = is_small(count), inner = is_small(long(mn));
  constexpr metal::memory_order relaxed = metal::memory_order_relaxed;
  ELEMENTS(u) {
    long b = u;
    const ulong k = phase == 0 ? 0
                    : phase == 1 ? ulong(split(b, runs, du, small))
                                 : ulong(split(b, long(mn), du, small));
    device int *st = stp + ulong(b) * NX_SP_ST_WORDS;
    device metal::atomic_uint *scan =
        (device metal::atomic_uint *)(st + NX_SP_ST_BAD);
    device const float *src = a + ulong(b) * mn * P;
    if (phase == 0) {
      metal::atomic_store_explicit(&scan[0], 0u, relaxed);
      metal::atomic_store_explicit(&scan[1], 0u, relaxed);
      continue;
    }
    if (phase == 1) {
      const ulong e = metal::min(mn * P, (k + 1) * NX_SP_SCAN_RUN);
      bool bad = false;
      float big = 0;
      for (ulong q = k * NX_SP_SCAN_RUN; q < e; q++) {
        const float v = flush(src[q]);
        bad = bad || v - v != 0;
        big = fmax_(big, fabs_(v));
      }
      if (bad) metal::atomic_store_explicit(&scan[0], 1u, relaxed);
      metal::atomic_fetch_max_explicit(&scan[1], as_type<uint>(big), relaxed);
      continue;
    }
    const bool ok = metal::atomic_load_explicit(&scan[0], relaxed) == 0;
    const float big =
        as_type<float>(metal::atomic_load_explicit(&scan[1], relaxed));
    const int ex = ok && big != 0 ? -ilogb_(big) : 0;
    long i = long(k); /* k = i K + j */
    const long j = split(i, K, dk, inner);
    device const float *v = src + (m >= n ? i * n + j : j * n + i) * P;
    device float *to = x + (b * sb + i * rs + j * cs) * P;
    for (int p = 0; p < P; p++) to[p] = ok ? scaled(flush(v[p]), ex) : 0.0f;
    if (k == 0) st[NX_SP_ST_OK] = ok, st[NX_SP_ST_EX] = ex;
  }
}

/* The K x K upper triangle R of each M x K matrix of [f], row-major, zeros
   below it, into [x] at the stage's places. [du] and [dk] are the divisor
   words of K² and of K. */
static inline void bd_triu(grp g, long gx, long ngx, device const float *f,
                           device float *x, long M, long K, long sb, long rs,
                           long cs, int P, ulong du, ulong dk, long first,
                           long count) {
  const bool small = is_small(count), inner = is_small(K * K);
  ELEMENTS(u) {
    long b = u;
    long i = split(b, K * K, du, small);
    const long j = split(i, K, dk, inner);
    device const float *v = f + (b * M * K + i * K + j) * P;
    device float *to = x + (b * sb + i * rs + j * cs) * P;
    for (int p = 0; p < P; p++) to[p] = i <= j ? v[p] : 0.0f;
  }
}

/* X = [Z 0; 0 I], [rows] x [cols], from the K x K matrices of [z],
   row-major, into [x] at the stage's places; NaN where the matrix's first
   value in [s] is, as a matrix that failed has it. [du] and [dc] are the
   divisor words of rows cols and of cols. */
static inline void bd_lift(grp g, long gx, long ngx, device const float *z,
                           device const float *s, device float *x, long K,
                           long rows, long cols, long sb, long rs, long cs,
                           int P, ulong du, ulong dc, long first, long count) {
  const bool small = is_small(count), inner = is_small(rows * cols);
  ELEMENTS(u) {
    long b = u;
    long i = split(b, rows * cols, du, small);
    const long j = split(i, cols, dc, inner);
    device const float *v = z + (b * K * K + i * K + j) * P;
    device float *to = x + (b * sb + i * rs + j * cs) * P;
    const float s0 = s[b * K];
    for (int p = 0; p < P; p++)
      to[p] = s0 != s0           ? nan_()
              : i < K && j < K   ? v[p]
              : i == j && p == 0 ? 1.0f
                                 : 0.0f;
  }
}

/* The left reflector of column c, H = I − τ v vᴴ, v = g(c:M, c) with
   its unit stored; d[c] = β. One group a matrix. */
template <class T>
static inline void bd_left(grp g, long gx, long ngx, threadgroup float *sh,
                           device uchar *wsp, long M, int c,
                           constant bd_layout &l, long first, long count) {
  for (long b = first + gx; b < count; b += ngx) {
    const bd_ws<T> ws = bd_of<T>(wsp, b, l);
    device T *alpha = &G(c, c);
    const T tau = reflector<T>(g, alpha, alpha + 1, M - c - 1, 1, sh);
    if (g.tid == 0) {
      ws.d[c] = re(T(*alpha));
      ws.tauq[c] = tau;
      *alpha = elt<T>(1);
    }
    barrier();
  }
}

/* w_j = vᴴ g(c:M, j), j in (c, K): a group a column, its sum by the
   group's fixed tree. */
template <class T>
static inline void bd_wh(grp g, long gx, long ngx, threadgroup float *sh,
                         device uchar *wsp, long M, int K, int c,
                         constant bd_layout &l, long first, long count) {
  const int cols = K - c - 1;
  const bool small = is_small(count);
  for (long q = first + gx; q < count; q += ngx) {
    long b = q;
    const int j = c + 1 + int(split(b, cols, small));
    const bd_ws<T> ws = bd_of<T>(wsp, b, l);
    T s = elt<T>(0);
    for (long r = c + g.tid; r < M; r += g.nthr)
      s += conj(T(G(r, c))) * T(G(r, j));
    const float sr = bsum(g, re(s), sh),
                si = real_of<T>::cplx() ? bsum(g, im(s), sh) : 0.0f;
    if (g.tid == 0) ws.wv[j] = elt<T>(sr, si);
  }
}

/* g(c:M, c+1:K) −= conj(τ) v wᵀ: Hᴴ from the left. */
template <class T>
static inline void bd_updl(grp g, long gx, long ngx, device uchar *wsp, long M,
                           int K, int c, constant bd_layout &l, long first,
                           long count) {
  const long rows = M - c, els = rows * (K - c - 1);
  const bool small = is_small(count);
  ELEMENTS(q) {
    long b = q;
    long k = split(b, els, small);
    const long r = c + split(k, rows, small);
    const int j = c + 1 + int(k);
    const bd_ws<T> ws = bd_of<T>(wsp, b, l);
    G(r, j) = T(G(r, j)) - conj(T(ws.tauq[c])) * T(G(r, c)) * T(ws.wv[j]);
  }
}

/* The right reflector of row c, G = I − τ u uᴴ, u the conjugated row
   g(c, c+1:K) with its unit, stored as u; e[c] = β. One group a
   matrix. */
template <class T>
static inline void bd_right(grp g, long gx, long ngx, threadgroup float *sh,
                            device uchar *wsp, long M, int K, int c,
                            constant bd_layout &l, long first, long count) {
  for (long b = first + gx; b < count; b += ngx) {
    const bd_ws<T> ws = bd_of<T>(wsp, b, l);
    for (int j = c + 1 + g.tid; j < K; j += g.nthr) G(c, j) = conj(T(G(c, j)));
    barrier();
    device T *alpha = &G(c, c + 1);
    const T tau = reflector<T>(g, alpha, alpha + M, K - c - 2, ulong(M), sh);
    if (g.tid == 0) {
      ws.e[c] = re(T(*alpha));
      ws.taup[c] = tau;
      *alpha = elt<T>(1);
    }
    barrier();
  }
}

/* y_r = g(r, c+1:K) u, r in (c, M): a thread a row. */
template <class T>
static inline void bd_wn(grp g, long gx, long ngx, device uchar *wsp, long M,
                         int K, int c, constant bd_layout &l, long first,
                         long count) {
  const long rows = M - c - 1;
  const bool small = is_small(count);
  ELEMENTS(q) {
    long b = q;
    const long r = c + 1 + split(b, rows, small);
    const bd_ws<T> ws = bd_of<T>(wsp, b, l);
    T s = elt<T>(0);
    for (int j = c + 1; j < K; j++) s += T(G(r, j)) * T(G(c, j));
    ws.wv[r] = s;
  }
}

/* g(c+1:M, c+1:K) −= τ y uᴴ: G from the right. */
template <class T>
static inline void bd_updr(grp g, long gx, long ngx, device uchar *wsp, long M,
                           int K, int c, constant bd_layout &l, long first,
                           long count) {
  const long rows = M - c - 1, els = rows * (K - c - 1);
  const bool small = is_small(count);
  ELEMENTS(q) {
    long b = q;
    long k = split(b, els, small);
    const long r = c + 1 + split(k, rows, small);
    const int j = c + 1 + int(k);
    const bd_ws<T> ws = bd_of<T>(wsp, b, l);
    G(r, j) = T(G(r, j)) - T(ws.taup[c]) * T(ws.wv[r]) * conj(T(G(c, j)));
  }
}

/* The Golub-Kahan tridiagonal of B for bisection: zero diagonal and
   d0, e0, d1, … below it, 2K of each a matrix. */
static inline void bd_tgk(grp g, long gx, long ngx, device uchar *wsp, int K,
                          device float *dt, device float *et,
                          constant bd_layout &l, long first, long count) {
  const int n2 = 2 * K;
  const bool small = is_small(count);
  ELEMENTS(q) {
    long b = q;
    const int i = int(split(b, n2, small));
    const bd_ws<float> ws = bd_of<float>(wsp, b, l);
    dt[q] = 0;
    et[q] = i % 2 == 0 ? ws.d[i / 2] : i / 2 < K - 1 ? ws.e[i / 2] : 0.0f;
  }
}

/* s_j = max(λ, 0) 2^-e, λ = lam[b K + at + j step] of matrix b and e its
   stage's exponent; +0 for a zero, NaN for a matrix that is not finite or
   whose λ is NaN. */
static inline void bd_values(grp g, long gx, long ngx, device const float *lam,
                             device const int *stp, device float *s, long K,
                             long at, long step, long first, long count) {
  ELEMENTS(q) {
    const long b = q / K, j = q % K;
    device const int *st = stp + b * NX_SP_ST_WORDS;
    const float x = lam[b * K + at + j * step];
    s[q] = st[NX_SP_ST_OK] && x == x
               ? ldexp_(fmax_(x, 0.0f), -st[NX_SP_ST_EX]) + 0.0f
               : nan_();
  }
}

#undef G
#undef ELEMENTS

} // namespace sp

#endif
