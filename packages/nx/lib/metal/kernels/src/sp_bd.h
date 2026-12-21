/*---------------------------------------------------------------------------
   Copyright (c) 2026 The Raven authors. All rights reserved.
   SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*/

/* svd past the small path. g, a or aᴴ where a is wide, M x K with
   M >= K, is reduced to g = Q B Pᴴ, B real upper bidiagonal, by
   Householder reflectors from both sides (xGEBD2), each a few launches
   over every matrix: the reflector (one group a matrix), its product
   with the trailing matrix (a group a column, or a thread a row), the
   rank-one update (a thread an element).

   B's singular values come by bisection on the Golub-Kahan matrix
   (sp_stedc.h's tri_bisect), the symmetric tridiagonal of zero diagonal
   whose eigenvalues are ±σ.

   Matrices are column-major here, element (i, j) of g at g[i + j M]. A
   matrix's workspace lies at the byte offsets its layout gives
   (bd_layout), which the host lays out for the call's format; a step of
   parts alone reads its format's g as [P] floats an element. A launch splits by its units, from [first] to [count] − 1,
   the bits not.

   This follows nx.amd's sp_bd.h. */

#ifndef NX_METAL_SP_BD_H
#define NX_METAL_SP_BD_H

#include "sp_block.h"

/* A large svd's workspace layout: the bytes of a matrix's workspace and
   the byte offsets of its arrays in them. */
struct bd_layout {
  long per, g, wv, tauq, taup, d, e, st, pt;
};

namespace sp {

template <class T> struct bd_ws {
  device T *g, *wv, *tauq, *taup, *pt;
  device float *d, *e;
  device int *st;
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
  ws.pt = (device T *)(p + l.pt);
  ws.d = (device float *)(p + l.d);
  ws.e = (device float *)(p + l.e);
  ws.st = (device int *)(p + l.st);
  return ws;
}

#define G(i, j) ws.g[(ulong)(i) + (ulong)(j) * M]

/* A thread an element: [q] over the launch's elements. */
#define ELEMENTS(q)                                                           \
  for (long q = first + gx * g.nthr + g.tid; q < count; q += ngx * g.nthr)

/* Stage: g from a (m x n, row-major), aᴴ where a is wide, read flushed,
   scaled by a power of 2 into nx.cpu's range; 0 and flagged where a is
   not finite. Three phases over the units from [first] to [count] − 1:
   0 clears a matrix's scan words, a thread a matrix; 1 scans a run of
   NX_SP_SCAN_RUN of a's floats for one that is not finite and for the
   largest magnitude, a thread a run (matrix, run); 2 stages an element
   and clears the reflectors' τ, a thread an element (matrix, element),
   element 0 writing the flag and the exponent. A maximum and a flag do
   not depend on the order the runs reach them. [du] and [dm] are the
   divisor words of a phase's units a matrix and of M. */
static inline void bd_stage(grp g, long gx, long ngx, device const float *a,
                            device uchar *wsp, long M, int K, long m, long n,
                            int P, int phase, ulong du, ulong dm,
                            constant bd_layout &l, long first, long count) {
  const float lo = sqrt_(lim::tiny()) / (2 * lim::eps());
  const ulong mn = ulong(m) * n;
  const long runs = long((mn * P + NX_SP_SCAN_RUN - 1) / NX_SP_SCAN_RUN);
  const bool small = is_small(count), inner = is_small(long(mn));
  constexpr metal::memory_order relaxed = metal::memory_order_relaxed;
  for (long u = first + gx * g.nthr + g.tid; u < count; u += ngx * g.nthr) {
    long b = u;
    const ulong k = phase == 0 ? 0
                    : phase == 1 ? ulong(split(b, runs, du, small))
                                 : ulong(split(b, long(mn), du, small));
    const bd_ws<float> ws = bd_of<float>(wsp, b, l);
    device metal::atomic_uint *scan =
        (device metal::atomic_uint *)(ws.st + NX_SP_ST_BAD);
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
    const int ex = scale_exp(big, lo, 1 / lo);
    long j = long(k); /* k = i + M j, column-major */
    const long i = split(j, M, dm, inner);
    device const float *v =
        src + (m >= n ? ulong(i) * n + j : ulong(j) * n + i) * P;
    device float *gk = ws.g + k * P;
    gk[0] = ok ? scaled(flush(v[0]), ex) : 0.0f;
    if (P == 2) {
      const float vi = flush(v[1]);
      gk[1] = ok ? scaled(m >= n ? vi : -vi, ex) : 0.0f;
    }
    if (k < ulong(K))
      for (int p = 0; p < P; p++) ws.taup[k * P + p] = ws.tauq[k * P + p] = 0;
    if (k == 0) ws.st[NX_SP_ST_OK] = ok, ws.st[NX_SP_ST_EX] = ex;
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

/* Columns past a chunk

   A column whose x (bd_left's) or v (bd_wh's) passes NX_SP_BD_CHUNK rows
   sums in chunks of that many rows, x's numbered from c + 1 and v's from
   c, each chunk a group, its thread t taking rows t, t + 256, … of it and
   the group's fixed tree closing them; then one group sums the chunks'
   partials in chunk order, its thread t taking chunks t, t + 256, …, and
   its tree closing them. The partials lie at the layout's [pt]. */

/* The rows [lo, hi) of chunk [q] of [len] rows. */
static inline void chunk_rows(long q, long len, thread long &lo,
                              thread long &hi) {
  lo = q * NX_SP_BD_CHUNK;
  hi = metal::min(len, lo + NX_SP_BD_CHUNK);
}

/* The reflector of column c past a chunk, a group a (matrix, chunk) of
   its x = g(c+1:M, c): in [phase] 0 x's partial sum of squares and
   largest part; in phase 1, of a matrix whose sum left the safe range
   (st's SCALED), the sum of squares of x over the largest part. */
template <class T>
static inline void bd_lsum(grp g, long gx, long ngx, threadgroup float *sh,
                           device uchar *wsp, long M, int c, int phase,
                           long chunks, ulong dchunks, constant bd_layout &l,
                           long first, long count) {
  const long len = M - c - 1;
  const bool small = is_small(count);
  for (long u = first + gx; u < count; u += ngx) {
    long b = u;
    const long q = split(b, chunks, dchunks, small);
    const bd_ws<T> ws = bd_of<T>(wsp, b, l);
    device float *pt = (device float *)ws.pt;
    if (phase == 1 && ws.st[NX_SP_ST_SCALED] == 0) continue;
    const float big = as_type<float>(ws.st[NX_SP_ST_XBIG]);
    long lo, hi;
    chunk_rows(q, len, lo, hi);
    device T *x = &G(c + 1, c);
    float s = 0, m = 0;
    for (long i = lo + g.tid; i < hi; i += g.nthr) {
      const T xi = x[i];
      if (phase == 0) {
        s += abs2(xi);
        m = fmax_(m, fmax_(fabs_(re(xi)), fabs_(im(xi))));
      } else {
        s += abs2(cdiv(xi, elt<T>(big)));
      }
    }
    s = bsum(g, s, sh);
    if (phase == 0) m = bmax(g, m, sh);
    if (g.tid == 0) {
      pt[2 * q] = s;
      if (phase == 0) pt[2 * q + 1] = m;
    }
  }
}

/* The reflector's scalar part (xLARFG) from x's norm [xnorm]: β, τ and
   the scale x takes, τ = 0 where x and α's imaginary part are zero. A
   β below the safe minimum is found again at α and x times 2^103, the
   one rescaling a float32 needs, x's norm then [xnorm] times 2^103.
   Thread 0. */
template <class T>
static inline void bd_lfinish(bd_ws<T> ws, long M, int c, float xnorm) {
  const float sm = safmin();
  const T a0 = G(c, c);
  float ar = re(a0), ai = im(a0);
  int knt = 0;
  T tau = elt<T>(0), sc = elt<T>(1);
  float beta = ar;
  if (xnorm != 0 || ai != 0) {
    beta = ar >= 0 ? -lapy3(ar, ai, xnorm) : lapy3(ar, ai, xnorm);
    if (fabs_(beta) < sm) {
      knt = 1;
      ar *= 1 / sm, ai *= 1 / sm, xnorm *= 1 / sm;
      const float an = lapy3(ar, ai, xnorm);
      beta = ar >= 0 ? -an : an;
    }
    tau = elt<T>((beta - ar) / beta, -(ai / beta));
    sc = elt<T>(ar - beta, ai);
    if (knt) beta *= sm;
  }
  ws.d[c] = beta;
  ws.tauq[c] = tau;
  G(c, c) = elt<T>(1);
  ws.st[NX_SP_ST_KNT] = knt;
  ws.st[NX_SP_ST_SCRE] = as_type<int>(re(sc));
  ws.st[NX_SP_ST_SCIM] = as_type<int>(im(sc));
}

/* The reflector's partials closed, a group a matrix: in [phase] 0 the
   sum of squares q; where q lies in [safmin, 1/safmin], or is NaN, or x's
   largest part is 0, x's norm is √q and the reflector is finished, and
   otherwise st's SCALED is set with the largest part; in phase 1, of a
   SCALED matrix, the norm is the largest part times the root of the
   scaled sum. */
template <class T>
static inline void bd_lfin(grp g, long gx, long ngx, threadgroup float *sh,
                           device uchar *wsp, long M, int c, int phase,
                           long chunks, constant bd_layout &l, long first,
                           long count) {
  const float sm = safmin();
  for (long b = first + gx; b < count; b += ngx) {
    const bd_ws<T> ws = bd_of<T>(wsp, b, l);
    device const float *pt = (device const float *)ws.pt;
    if (phase == 1 && ws.st[NX_SP_ST_SCALED] == 0) continue;
    float s = 0, m = 0;
    for (long q = g.tid; q < chunks; q += g.nthr) {
      s += pt[2 * q];
      if (phase == 0) m = fmax_(m, pt[2 * q + 1]);
    }
    s = bsum(g, s, sh);
    if (phase == 0) m = bmax(g, m, sh);
    if (g.tid == 0) {
      if (phase == 1) {
        bd_lfinish(ws, M, c, as_type<float>(ws.st[NX_SP_ST_XBIG]) * sqrt_(s));
      } else if ((s >= sm && s <= 1 / sm) || s != s || m == 0) {
        ws.st[NX_SP_ST_SCALED] = 0;
        bd_lfinish(ws, M, c, sqrt_(s));
      } else {
        ws.st[NX_SP_ST_SCALED] = 1;
        ws.st[NX_SP_ST_XBIG] = as_type<int>(m);
      }
    }
    barrier();
  }
}

/* x ← x 2^(103 knt) / sc, the reflector's v below its unit, a group a
   (matrix, chunk); x stays where τ = 0. */
template <class T>
static inline void bd_lscale(grp g, long gx, long ngx, device uchar *wsp,
                             long M, int c, long chunks, ulong dchunks,
                             constant bd_layout &l, long first, long count) {
  const long len = M - c - 1;
  const bool small = is_small(count);
  for (long u = first + gx; u < count; u += ngx) {
    long b = u;
    const long q = split(b, chunks, dchunks, small);
    const bd_ws<T> ws = bd_of<T>(wsp, b, l);
    const T sc = elt<T>(as_type<float>(ws.st[NX_SP_ST_SCRE]),
                        as_type<float>(ws.st[NX_SP_ST_SCIM]));
    const bool knt = ws.st[NX_SP_ST_KNT] != 0;
    if (T(ws.tauq[c]) == elt<T>(0)) continue;
    long lo, hi;
    chunk_rows(q, len, lo, hi);
    device T *x = &G(c + 1, c);
    for (long i = lo + g.tid; i < hi; i += g.nthr) {
      const T xi = knt ? T(x[i]) * elt<T>(1 / safmin()) : T(x[i]);
      x[i] = cdiv(xi, sc);
    }
  }
}

/* w_j's partials past a chunk, a group a (matrix, column j in (c, K),
   chunk of v = g(c:M, c)), into pt[(j − c − 1) chunks + chunk]. */
template <class T>
static inline void bd_whc(grp g, long gx, long ngx, threadgroup float *sh,
                          device uchar *wsp, long M, int K, int c, long chunks,
                          ulong dchunks, ulong dcols, constant bd_layout &l,
                          long first, long count) {
  const long len = M - c;
  const int cols = K - c - 1;
  const bool small = is_small(count);
  for (long u = first + gx; u < count; u += ngx) {
    long b = u;
    const long q = split(b, chunks, dchunks, small);
    const int jc = int(split(b, cols, dcols, small));
    const bd_ws<T> ws = bd_of<T>(wsp, b, l);
    long lo, hi;
    chunk_rows(q, len, lo, hi);
    T s = elt<T>(0);
    for (long r = c + lo + g.tid; r < c + hi; r += g.nthr)
      s += conj(T(G(r, c))) * T(G(r, c + 1 + jc));
    const float sr = bsum(g, re(s), sh),
                si = real_of<T>::cplx() ? bsum(g, im(s), sh) : 0.0f;
    if (g.tid == 0) ws.pt[long(jc) * chunks + q] = elt<T>(sr, si);
  }
}

/* w_j from its column's partials in chunk order, a group a (matrix,
   column j in (c, K)). */
template <class T>
static inline void bd_whfin(grp g, long gx, long ngx, threadgroup float *sh,
                            device uchar *wsp, int K, int c, long chunks,
                            ulong dcols, constant bd_layout &l, long first,
                            long count) {
  const int cols = K - c - 1;
  const bool small = is_small(count);
  for (long u = first + gx; u < count; u += ngx) {
    long b = u;
    const int jc = int(split(b, cols, dcols, small));
    const bd_ws<T> ws = bd_of<T>(wsp, b, l);
    T s = elt<T>(0);
    for (long q = g.tid; q < chunks; q += g.nthr)
      s += T(ws.pt[long(jc) * chunks + q]);
    const float sr = bsum(g, re(s), sh),
                si = real_of<T>::cplx() ? bsum(g, im(s), sh) : 0.0f;
    if (g.tid == 0) ws.wv[c + 1 + jc] = elt<T>(sr, si);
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

/* The values alone: σ_j the eigenvalue K − 1 − j above K of the
   Golub-Kahan matrix, from [lam] (ascending, K a matrix). */
static inline void bd_values(grp g, long gx, long ngx, device uchar *wsp,
                             int K, device const float *lam, device float *s,
                             constant bd_layout &l, long first, long count) {
  ELEMENTS(q) {
    const long b = q / K;
    const int j = int(q % K);
    const bd_ws<float> ws = bd_of<float>(wsp, b, l);
    const float x = fmax_(lam[b * K + K - 1 - j], 0.0f);
    s[q] = ws.st[NX_SP_ST_OK] ? ldexp_(x, -ws.st[NX_SP_ST_EX]) + 0.0f : nan_();
  }
}

#undef G
#undef ELEMENTS

} // namespace sp

#endif
