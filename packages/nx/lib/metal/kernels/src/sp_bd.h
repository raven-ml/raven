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
   reflectors from both sides, as LAPACK's blocked xGEBRD: panels of NB
   columns and rows (xLABRD), two launches a column c over every matrix,
   then the trailing update g −= V Yᴴ + X U as two products, U the
   panel's rows of g. bd_col, a group a block of BW rows, finishes X's
   column of row c − 1's reflector, brings column c up to date and sums
   its parts, and its last group to finish makes c's left reflector;
   bd_row, a SIMD-group a column, makes Y's column, brings row c up to
   date, and its last group makes the right reflector. Each reads the
   trailing matrix once, as a product with a reflector.

   B's singular values alone come by bisection (sp_stedc.h's tri_bisect) on
   the Golub-Kahan matrix T, the symmetric tridiagonal of order 2K and zero
   diagonal whose eigenvalues are ±σ. With vectors, eigh's divide and
   conquer takes T: the vector of +σ_j holds y_j, B's right vector over √2,
   at its even rows and x_j, the left one over √2, at its odd rows. Both
   halves are then made orthonormal by a Householder QR, X = U R and
   Y = V R', each column taking the sign of its R(j, j), and Q U and P V are
   S's vectors.

   Why the QRs keep the residual. T's pairs give B Y = X S + O(u ‖B‖), and
   (x_j, −y_j) is as good a vector of −σ_j, so xᵢᵀ x_j and yᵢᵀ y_j are
   O(u ‖B‖ / max(σᵢ, σ_j)): the halves of a value near 0 are neither
   orthogonal nor of one length, and may vanish. The columns go in
   descending order of σ. While σ_j is large beside u ‖B‖, R(i, j), i < j,
   is O(u ‖B‖ / σᵢ), so R S differs from S by R(i, j) σ_j, O(u ‖B‖) as
   σ_j <= σᵢ, and so does R'. The columns after those lie, whatever their
   halves held, in the complements of accurate singular subspaces, where B
   is itself O(u ‖B‖), as their σ are. In another order R(i, j) σ_j has no
   such bound: a column would be corrected against one of a smaller σ, as
   far from orthogonal to it as that σ is near 0.

   g is column-major, element (i, j) at g[i + j K]. A matrix's workspace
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
  long per, g, x, y, u, tauq, taup, d, e, tt, parts;
};

namespace sp {

#define NB NX_SP_TNB
#define BW NX_SP_BD_ROWS
#define TP (2 * NB + 1)

/* The reduction's arrays: g; X and Y, K x NB, column-major; the last right
   reflector u; the reflectors' τ; d and e; the last reflector's products
   with the panel's columns, t1 and t2 or s1 and s2, NB each, then the
   next one's α; TP sums a block of BW rows or columns. */
template <class T> struct bd_ws {
  device T *g, *x, *y, *u, *tauq, *taup, *tt, *parts;
  device float *d, *e;
};

/* The views of matrix [b]'s workspace. */
template <class T>
static inline bd_ws<T> bd_of(device uchar *base, long b,
                             constant bd_layout &l) {
  bd_ws<T> ws;
  device uchar *p = base + ulong(b) * ulong(l.per);
  ws.g = (device T *)(p + l.g);
  ws.x = (device T *)(p + l.x);
  ws.y = (device T *)(p + l.y);
  ws.u = (device T *)(p + l.u);
  ws.tauq = (device T *)(p + l.tauq);
  ws.taup = (device T *)(p + l.taup);
  ws.d = (device float *)(p + l.d);
  ws.e = (device float *)(p + l.e);
  ws.tt = (device T *)(p + l.tt);
  ws.parts = (device T *)(p + l.parts);
  return ws;
}


/* A thread an element: [q] over the launch's elements. */
#define ELEMENTS(q)                                                           \
  for (long q = first + gx * g.nthr + g.tid; q < count; q += ngx * g.nthr)

/* Stage: S from a (m x n, row-major, read flushed), scaled by the power
   of 2 that brings its largest part into [1, 2), so that no norm of a
   column overflows; 0 and flagged where a is not finite. Element (i, j)
   of matrix b lands at x[b sb + i rs + j cs]. [st] holds NX_SP_ST_WORDS a
   matrix. Three phases over the units from [first] to [count] − 1: 0 clears a
   matrix's scan words and its ticket, a thread a matrix; 1 scans a run of
   NX_SP_SCAN_RUN of a's floats for one that is not finite and for the largest
   magnitude, a thread a run (matrix, run); 2 stages an element, a thread an
   element (matrix, element), element 0 writing the flag and the exponent. A
   maximum and a flag do not depend on the order the runs reach them. [du] and
   [dk] are the divisor words of a phase's units a matrix and of K. */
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
      st[NX_SP_ST_TICKET] = 0;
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
   row-major, [zp] floats an element, into [x] at the stage's places; NaN
   where the matrix's first value in [s] is, as a matrix that failed has it.
   Under [r], K x K floats a matrix, column j is negated where r(j, j) < 0.
   [du] and [dc] are the divisor words of rows cols and of cols. */
static inline void bd_lift(grp g, long gx, long ngx, device const float *z,
                           device const float *s, device const float *r,
                           device float *x, long K, long rows, long cols,
                           long sb, long rs, long cs, int zp, int P, ulong du,
                           ulong dc, long first, long count) {
  const bool small = is_small(count), inner = is_small(rows * cols);
  ELEMENTS(u) {
    long b = u;
    long i = split(b, rows * cols, du, small);
    const long j = split(i, cols, dc, inner);
    const bool core = i < K && j < K;
    device const float *v = z + (b * K * K + i * K + j) * zp;
    device float *to = x + (b * sb + i * rs + j * cs) * P;
    const float s0 = s[b * K];
    const bool neg = core && r && r[b * K * K + j * K + j] < 0;
    for (int p = 0; p < P; p++)
      to[p] = s0 != s0           ? nan_()
              : core && p < zp   ? (neg ? -v[p] : v[p])
              : core             ? 0.0f
              : i == j && p == 0 ? 1.0f
                                 : 0.0f;
  }
}

/* A reflector H = I − τ v vᴴ with Hᴴ [α; x] = [β; 0], β real (xLARFG):
   v = [1; s x]. */
template <class T> struct bd_refl {
  T tau, s;
  float beta;
};

/* The reflector of α and [q] = ‖x‖². The stage leaves ‖g‖ at least 1, so an
   ‖x‖ below 2^-48, under u² ‖g‖, counts as 0, and s x is then 0: at most 2K
   of them, of norm under √(2K) u² ‖g‖ together, below a rounding of ‖g‖ at any
   order. Past it a square that flushes is below 2^-30 of the sum, and nothing
   overflows. */
template <class T> static inline bd_refl<T> bd_reflector(T alpha, float q) {
  const float ar = re(alpha), ai = im(alpha);
  bd_refl<T> h;
  h.tau = h.s = elt<T>(0);
  h.beta = ar;
  const bool none = q < 0x1p-96f;
  if (none && ai == 0) return h;
  const float x = none ? hypot_(ar, ai) : sqrt_(ar * ar + ai * ai + q);
  h.beta = ar >= 0 ? -x : x;
  h.tau = elt<T>((h.beta - ar) / h.beta, -(ai / h.beta));
  if (!none) h.s = cdiv(elt<T>(1), elt<T>(ar - h.beta, ai));
  return h;
}

/* bd_col's and bd_row's threadgroup memory: a SIMD-group's products a row, a
   block's x, the sums over the blocks, the reflector, the ticket's word. */
template <class T> struct bd_lds {
  T rows[NX_SP_THREADS / 32 * BW], xs[BW], sums[TP];
  bd_refl<T> h;
  uint flag;
};
static_assert(sizeof(bd_lds<cf>) <= NX_SP_BD_LDS, "bd_col's memory");

/* What the groups of a launch write and its last group reads, through
   coherent pointers, so that the fence before the ticket makes each part
   visible to it. */
template <class T> static inline coherent(device) device T *shared(device T *p) {
  return (coherent(device) device T *)p;
}

/* The [n] sums of the [per] blocks at [p0], sum v at slot(v), into
   lds.sums: a thread a sum, its blocks in order. Then sum 0's reflector
   into lds.h. */
template <class T, class S>
static inline bd_refl<T> bd_combine(grp g, threadgroup bd_lds<T> &lds,
                                    coherent(device) device const T *p0,
                                    int per, int n, S slot, T alpha) {
  if (g.tid < n) {
    const int at = slot(g.tid);
    T z = elt<T>(0);
    for (int k = 0; k < per; k++) z += T(p0[ulong(k) * TP + at]);
    lds.sums[g.tid] = z;
  }
  barrier();
  if (g.tid == 0) lds.h = bd_reflector<T>(alpha, re(T(lds.sums[0])));
  barrier();
  return lds.h;
}

/* For panel [j0] of [nbk] columns, i <= nbk: X's column p = i − 1, then
   column c = j0 + i brought up to date and its left reflector H = I −
   τ v vᴴ, v = g(c:K, c) with its unit stored, d[c] = β. A group a block of
   BW rows, a lane a row; the rows' products with row c − 1's reflector a
   SIMD-group a slice of the columns. A launch takes the units (matrix,
   block) from [first] to [count] − 1; the ticket in [stp] counts a
   matrix's blocks over the launches that split them. */
template <class T>
static inline void bd_col(grp g, long gx, long ngx, threadgroup uchar *ldsp,
                          device uchar *wsp, device int *stp, int n, int j0,
                          int nbk, int i, constant bd_layout &l, long first,
                          long count) {
  threadgroup bd_lds<T> &lds = *(threadgroup bd_lds<T> *)ldsp;
  const int t = g.tid, lane = t % 32, warp = t / 32, nw = g.nthr / 32;
  const int c = j0 + i, k0 = c / BW, per = (n + BW - 1) / BW - k0;
  const bool small = is_small(count);
  for (long u = first + gx; u < count; u += ngx) {
    long b = u;
    const int k = k0 + int(split(b, per, small)), r = k * BW + lane;
    const bd_ws<T> ws = bd_of<T>(wsp, b, l);
    coherent(device) device T *xp = shared(ws.x), *vc = shared(&M(ws.g, 0, c));
    coherent(device) device T *parts = shared(ws.parts),
                              *alpha = shared(ws.tt + 2 * NB);
    const bool in = warp == 0 && r >= c && r < n;
    if (i > 0) {
      /* X(r, p) = τ (g(r, c:K) u − V(r, 0:i) s1 − X(r, 0:p) s2), row
         c − 1's u, s1 and s2 bd_row's. */
      const int p = i - 1;
      T y = elt<T>(0);
      if (r < n)
        for (int j = c + warp; j < n; j += nw)
          y += T(M(ws.g, r, j)) * T(ws.u[j]);
      lds.rows[t] = y;
      barrier();
      if (in) {
        y = lds.rows[lane];
        for (int w = 1; w < nw; w++) y += T(lds.rows[w * 32 + lane]);
        for (int q = 0; q < i; q++) y -= T(M(ws.g, r, j0 + q)) * T(ws.tt[q]);
        for (int q = 0; q < p; q++) y -= T(M(xp, r, q)) * T(ws.tt[NB + q]);
        M(xp, r, p) = T(ws.taup[c - 1]) * y;
      }
      barrier();
    }
    if (i == nbk) continue;
    /* g(c:K, c) −= V(c:K, 0:i) conj(Y(c, 0:i))ᵀ + X(c:K, 0:i) U(0:i, c) */
    T x = elt<T>(0);
    if (in) {
      T y = vc[r];
      for (int q = 0; q < i; q++)
        y -= T(M(ws.g, r, j0 + q)) * conj(T(M(ws.y, c, q))) +
             T(M(xp, r, q)) * T(M(ws.g, j0 + q, c));
      if (r == c) *alpha = y, y = elt<T>(1);
      else x = y;
      vc[r] = y;
    }
    if (warp == 0) lds.xs[lane] = x;
    barrier();
    /* The block's sums: ‖x‖², and x's products with V's and X's columns. */
    x = lds.xs[lane];
    coherent(device) device T *pk = parts + ulong(k) * TP;
    for (int v = warp; v <= 2 * i; v += nw) {
      T a = elt<T>(0);
      if (r > c && r < n)
        a = v == 0 ? elt<T>(abs2(x))
                   : conj(v <= i ? T(M(ws.g, r, j0 + v - 1))
                                 : T(M(xp, r, v - 1 - i))) *
                         x;
      a = warp_sum(a);
      if (lane == 0) pk[v <= i ? v : NB + v - i] = a;
    }
    if (per > 1 &&
        !nx_last((device metal::atomic_uint *)(stp + ulong(b) * NX_SP_ST_WORDS +
                                               NX_SP_ST_TICKET),
                 uint(per), uint(t), &lds.flag))
      continue;
    barrier();
    /* The last block makes the reflector, v, and t1 = V(c:K, 0:i)ᴴ v, t2 =
       X(c:K, 0:i)ᴴ v, v's first element 1. */
    const bd_refl<T> h = bd_combine<T>(
        g, lds, parts + ulong(k0) * TP, per, 2 * i + 1,
        [&](int v) { return v <= i ? v : NB + v - i; }, T(*alpha));
    if (t == 0) ws.d[c] = h.beta, ws.tauq[c] = h.tau;
    if (t < 2 * i) {
      const T top = t < i ? T(M(ws.g, c, j0 + t)) : T(M(xp, c, t - i));
      ws.tt[t < i ? t : NB + t - i] = conj(top) + h.s * T(lds.sums[t + 1]);
    }
    for (int q = c + 1 + t; q < n; q += g.nthr) vc[q] = T(vc[q]) * h.s;
    barrier();
  }
}

/* For row c = j0 + i: Y(c+1:K, i) = τ (g(c:K, c+1:K)ᴴ v − Y(c+1:K, 0:i)
   t1 − U(0:i, c+1:K)ᴴ t2), U(q, j) = g(j0 + q, j); then the row brought up
   to date and its right reflector G = I − τ u uᴴ, u over its conjugate,
   conj(u) stored in the row and u apart, each with its unit, e[c] = β. A
   group a block of BW columns, a SIMD-group a column; units and ticket as
   bd_col's. */
template <class T>
static inline void bd_row(grp g, long gx, long ngx, threadgroup uchar *ldsp,
                          device uchar *wsp, device int *stp, int n, int j0,
                          int i, constant bd_layout &l, long first,
                          long count) {
  threadgroup bd_lds<T> &lds = *(threadgroup bd_lds<T> *)ldsp;
  const int t = g.tid, lane = t % 32, warp = t / 32, nw = g.nthr / 32;
  const int c = j0 + i, k0 = (c + 1) / BW, per = (n + BW - 1) / BW - k0;
  const bool small = is_small(count);
  for (long a0 = first + gx; a0 < count; a0 += ngx) {
    long b = a0;
    const int k = k0 + int(split(b, per, small));
    const bd_ws<T> ws = bd_of<T>(wsp, b, l);
    coherent(device) device T *yi = shared(&M(ws.y, 0, i)), *up = shared(ws.u);
    coherent(device) device T *parts = shared(ws.parts),
                              *alpha = shared(ws.tt + 2 * NB);
    for (int jj = warp; jj < BW; jj += nw) {
      const int j = k * BW + jj;
      if (j <= c || j >= n) {
        if (lane == 0) lds.xs[jj] = elt<T>(0);
        continue;
      }
      const T gcj = M(ws.g, c, j);
      T y = elt<T>(0);
      for (int r = c + lane; r < n; r += 32)
        y += conj(T(M(ws.g, r, j))) * T(M(ws.g, r, c));
      if (lane < i)
        y -= T(M(ws.y, j, lane)) * T(ws.tt[lane]) +
             conj(T(M(ws.g, j0 + lane, j))) * T(ws.tt[NB + lane]);
      y = T(ws.tauq[c]) * warp_sum(y);
      /* g(c, j) −= V(c, 0:i+1) conj(Y(j, 0:i+1)) + X(c, 0:i) U(0:i, j),
         V(c, i) = 1. */
      T z = elt<T>(0);
      if (lane < i)
        z = T(M(ws.g, c, j0 + lane)) * conj(T(M(ws.y, j, lane))) +
            T(M(ws.x, c, lane)) * T(M(ws.g, j0 + lane, j));
      z = conj(gcj - (warp_sum(z) + conj(y)));
      if (lane == 0) {
        yi[j] = y;
        if (j == c + 1) *alpha = z;
        else up[j] = z;
        lds.xs[jj] = j > c + 1 ? z : elt<T>(0);
      }
    }
    barrier();
    /* The block's sums: ‖x‖², x = conj(g(c, c+2:K)), and x's products with
       Y's columns and U's rows. */
    const int j = k * BW + lane;
    const T x = lds.xs[lane];
    coherent(device) device T *pk = parts + ulong(k) * TP;
    for (int v = warp; v <= 2 * i + 1; v += nw) {
      T a = elt<T>(0);
      if (j > c + 1 && j < n)
        a = v == 0       ? elt<T>(abs2(x))
            : v <= i     ? conj(T(M(ws.y, j, v - 1))) * x
            : v == i + 1 ? conj(T(yi[j])) * x
                         : T(M(ws.g, j0 + v - i - 2, j)) * x;
      a = warp_sum(a);
      if (lane == 0) pk[v <= i + 1 ? v : NB + v - i - 1] = a;
    }
    if (per > 1 &&
        !nx_last((device metal::atomic_uint *)(stp + ulong(b) * NX_SP_ST_WORDS +
                                               NX_SP_ST_TICKET),
                 uint(per), uint(t), &lds.flag))
      continue;
    barrier();
    /* The last block makes the reflector, u, and s1 = Y(c+1:K, 0:i+1)ᴴ u,
       s2 = U(0:i, c+1:K) u, u's first element 1. */
    const bd_refl<T> h = bd_combine<T>(
        g, lds, parts + ulong(k0) * TP, per, 2 * i + 2,
        [&](int v) { return v <= i + 1 ? v : NB + v - i - 1; }, T(*alpha));
    if (t == 0) {
      ws.e[c] = h.beta, ws.taup[c] = h.tau;
      M(ws.g, c, c + 1) = up[c + 1] = elt<T>(1);
    }
    if (t <= 2 * i) {
      const T top = t < i    ? conj(T(M(ws.y, c + 1, t)))
                    : t == i ? conj(T(yi[c + 1]))
                             : T(M(ws.g, j0 + t - i - 1, c + 1));
      ws.tt[t <= i ? t : NB + t - i - 1] = top + h.s * T(lds.sums[t + 1]);
    }
    for (int q = c + 2 + t; q < n; q += g.nthr) {
      const T v = T(up[q]) * h.s;
      up[q] = v;
      M(ws.g, c, q) = conj(v);
    }
    barrier();
  }
}

/* B's Golub-Kahan matrix T: a zero diagonal and d0, e0, d1, … below it, 2K
   of each a matrix. */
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

/* The halves of T's vectors of its K largest values, descending, from the
   2K x 2K [q], a column a vector of ascending values: matrix z < nb of [h],
   K x K, row-major, holds X of matrix z, its rows q's odd ones, and matrix
   nb + z holds Y, its even ones. [du] and [dk] are the divisor words of K²
   and of K. */
static inline void bd_halves(grp g, long gx, long ngx, device const float *q,
                             ulong qs, device float *h, long nb, long K,
                             ulong du, ulong dk, long first, long count) {
  const bool small = is_small(count), inner = is_small(K * K);
  ELEMENTS(u) {
    long z = u;
    long i = split(z, K * K, du, small);
    const long j = split(i, K, dk, inner);
    const bool left = z < nb;
    h[u] = q[ulong(left ? z : z - nb) * qs + ulong(2 * i + left) +
             ulong(2 * K - 1 - j) * ulong(2 * K)];
  }
}

/* s_j = max(λ, 0) 2^-e, λ = lam[b stride + at + j step] of matrix b and e its
   stage's exponent, and the solver's, [dcx]'s second word, where given; +0
   for a zero, NaN for a matrix that is not finite, whose λ is NaN, or whose
   solver failed, [dcx]'s first word. */
static inline void bd_values(grp g, long gx, long ngx, device const float *lam,
                             ulong stride, device const int *stp,
                             device const int *dcx, ulong es, device float *s,
                             long K, long at, long step, long first,
                             long count) {
  ELEMENTS(q) {
    const long b = q / K, j = q % K;
    device const int *st = stp + b * NX_SP_ST_WORDS;
    const float x = lam[ulong(b) * stride + ulong(at + j * step)];
    const bool ok = st[NX_SP_ST_OK] && !(dcx && dcx[ulong(b) * es]);
    const int ex = st[NX_SP_ST_EX] + (dcx ? dcx[ulong(b) * es + 1] : 0);
    s[q] = ok && x == x ? ldexp_(fmax_(x, 0.0f), -ex) + 0.0f : nan_();
  }
}

#undef NB
#undef BW
#undef TP
#undef ELEMENTS

} // namespace sp

#endif
