/*---------------------------------------------------------------------------
   Copyright (c) 2026 The Raven authors. All rights reserved.
   SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*/

/* svd past the small path. g, a or aᴴ where a is wide, M × K with
   M ≥ K, is reduced to g = Q B Pᴴ, B real upper bidiagonal, by
   Householder reflectors from both sides, as LAPACK's blocked xGEBRD:
   panels of NB columns and rows (xLABRD), two launches a column c over
   every matrix, then the trailing update g −= V Yᴴ + X U as two
   products, U the panel's rows of g. bd_col, a group a block of BW rows,
   finishes X's column of row c − 1's reflector, brings column c up to
   date and sums its parts, and its last group to finish makes c's left
   reflector; bd_row, a warp a column, makes Y's column, brings row c up
   to date, and its last group makes the right reflector. Each reads
   the trailing matrix once, as a product with a reflector. Sums run in
   a fixed order, as eigh's (sp_tridiag.h). A tall g is first factored
   as Q R by bd_qr's left reflectors alone, and R, staged by bd_restage,
   is reduced in its own K × K workspace; bd_lift brings R's vectors
   back for Q's reflectors (svd_large).

   B's singular values alone come by bisection on the Golub-Kahan matrix
   (sp_stedc.h's tri_bisect), the symmetric tridiagonal of zero diagonal
   whose eigenvalues are ±σ. With vectors, B = U_B Σ V_Bᵀ by implicit QR
   sweeps (xBDSQR, every bulge chased down), the sweeps' rotations made
   by one thread per matrix (bd_gen) and recorded, then applied to U_B's
   and V_B's rows by a thread per row, S sweeps per pass in a wavefront
   (bd_apply: Van Zee, van de Geijn and Quintana-Ortí, "Restructuring the
   tridiagonal and bidiagonal QR algorithms for performance", ACM TOMS
   40(3), 2014), so that each pass reads and writes a row once. Then
   u = Q U_B and v = P V_B by the reflectors' blocks, as in eigh.

   Matrices are column-major here, element (i, j) of g at g[i + j·M]. */

#include "sp_block.h"

#define S 8
#define NB NX_SP_BD_NB
#define BW 32
#define TP (2 * NB + 2)

/* A matrix's blocks of [rb] rows, BW but in bd_qr; bd_qr's rows a block,
   BW at a time, at most NX_SP_GROUPS blocks a matrix. */
D int bd_blocks(int64_t M, int rb = BW) { return (int)((M + rb - 1) / rb); }
D int bd_rows(int64_t M) {
  return BW * ((bd_blocks(M) + NX_SP_GROUPS - 1) / NX_SP_GROUPS);
}

template <class T> struct bd_ws {
  typedef typename real_of<T>::R R;
  T *g, *x, *y, *vc, *tm, *gg, *tauq, *taup;
  R *d, *e, *ub, *vb, *rec, *sc;
  int *sw, *st, cap;
  /* The reduction's: the column's α, then each block's sums (TP), t₁ and
     t₂ (2 NB), its reflector (64 bytes) and a ticket; X (M × NB) and Y
     (K × NB), column-major, over vc and w1, which the vectors take
     after. */
  T *parts, *tt, *xp, *yp;
  sp_refl<T> *h;
  uint32_t *ticket;
  /* The views of matrix [b]'s workspace, laid out for the call's format,
     [t] an element's bytes: a step of reals alone takes its format's
     workspace as T = R. */
  D bd_ws(void *base, int64_t b, int64_t M, int K, int gc, int t = sizeof(T)) {
    SP_BD_LAYOUT(l, M, K, gc, t, sizeof(R));
    char *p = (char *)base + (size_t)b * (size_t)SP_BD(l, per, PER);
    g = (T *)(p + SP_BD(l, g, G));
    x = (T *)(p + SP_BD(l, x, X));
    y = (T *)(p + SP_BD(l, y, Y));
    vc = (T *)(p + SP_BD(l, vc, VC));
    tm = (T *)(p + SP_BD(l, tm, TM));
    gg = (T *)(p + SP_BD(l, gg, GG));
    tauq = (T *)(p + SP_BD(l, tauq, TAUQ));
    taup = (T *)(p + SP_BD(l, taup, TAUP));
    d = (R *)(p + SP_BD(l, d, D));
    e = (R *)(p + SP_BD(l, e, E));
    ub = (R *)(p + SP_BD(l, ub, UB));
    vb = (R *)(p + SP_BD(l, vb, VB));
    rec = (R *)(p + SP_BD(l, rec, REC));
    sc = (R *)(p + SP_BD(l, sc, SC));
    sw = (int *)(p + SP_BD(l, sw, SW));
    st = (int *)(p + SP_BD(l, st, ST));
    cap = (int)SP_BD(l, cap, CAP);
    static_assert(sizeof(sp_refl<T>) <= 64, "the workspace's reflector");
    char *q = p + SP_BD(l, parts, PARTS);
    parts = (T *)q;
    tt = (T *)(q += (1 + (size_t)bd_blocks(M) * TP) * t);
    h = (sp_refl<T> *)(q += 2 * NB * t);
    ticket = (uint32_t *)(q + 64);
    xp = vc;
    yp = (T *)(p + SP_BD(l, w1, W1));
  }
  /* Block k's sums. */
  D T *part(int k) const { return parts + 1 + (size_t)k * TP; }
};

#define G(i, j) ws.g[(size_t)(i) + (size_t)(j) * M]
#define ARGS void *wsp, int64_t nb, int64_t M, int K, int gc

/* Stage: g from a (m × n, row-major), aᴴ where a is wide, scaled by a
   power of 2 into nx.cpu's range; 0 and flagged where a is not finite.
   Two launches over stage_groups(M) groups a matrix, [scan] then the
   copy, each group a share of a's elements, then of g's. */
template <class R>
NOINLINE void bd_stage(const R *a, ARGS, int64_t m, int64_t n, int scan, int P) {
  static SHARED R sh[256];
  const R small = sqrt(lim<R>::tiny()) / (2 * lim<R>::eps());
  const size_t mn = (size_t)m * n;
  const int groups = stage_groups(M);
  const size_t share = (mn + groups - 1) / groups;
  const bool sm = is_small(nb * groups);
  #pragma unroll 1
  for (int64_t q = bid_x(); q < nb * groups; q += ngx()) {
    int64_t b = q;
    const int s = (int)split(b, groups, sm);
    bd_ws<R> ws(wsp, b, M, K, gc, P * sizeof(R));
    const R *src = a + b * mn * P;
    R *pp = (R *)ws.parts;
    const size_t k0 = s * share, k1 = k0 + share < mn ? k0 + share : mn;
    if (scan) {
      R big = 0;
      #pragma unroll 1
      for (size_t k = k0 * P + tid(); k < k1 * P; k += nthr())
        big = fmax(big, finite_abs(src[k]));
      big = bmax(big, sh);
      if (tid() == 0) pp[s] = big;
      continue;
    }
    const R big = stage_max(pp, groups, sh);
    const bool ok = big < (R)INFINITY;
    const int ex = scale_exp(big, small, 1 / small);
    #pragma unroll 1
    for (size_t k = k0 + tid(); k < k1; k += nthr()) {
      int64_t i = k % M, j = k / M;
      const R *v = src + (m >= n ? (size_t)i * n + j : (size_t)j * n + i) * P;
      R *g = ws.g + k * P;
      g[0] = ok ? scaled(v[0], ex) : (R)0;
      if (P == 2) g[1] = ok ? scaled(m >= n ? v[1] : -v[1], ex) : (R)0;
    }
    if (s > 0) continue;
    #pragma unroll 1
    for (int j = tid(); j < K * P; j += nthr())
      ws.taup[j] = ws.tauq[j] = (R)0;
    if (tid() == 0)
      ws.st[NX_SP_ST_OK] = ok, ws.st[NX_SP_ST_EX] = ex, *ws.ticket = 0;
  }
}

/* Stage g, K × K, from R of a QR in the workspace at [src], [sper] bytes
   a matrix of M1 rows: its g's upper triangle at byte [sg], β at [sd],
   the status at [sst], whose flag and exponent g keeps. */
template <class R>
NOINLINE void bd_restage(ARGS, const char *src, int64_t sper, int64_t sg, int64_t sd,
                         int64_t sst, int64_t M1, int P) {
  const int64_t per = (int64_t)K * K;
  const bool small = is_small(nb * per);
  #pragma unroll 1
  for (int64_t q = (int64_t)bid_x() * nthr() + tid(); q < nb * per;
       q += (int64_t)ngx() * nthr()) {
    int64_t b = q;
    int64_t i = split(b, per, small);
    const int j = (int)split(i, K, small);
    bd_ws<R> ws(wsp, b, M, K, gc, P * sizeof(R));
    const char *w = src + b * sper;
    const R *r1 = (const R *)(w + sg) + (i + (size_t)j * M1) * P;
    R *g = ws.g + (i + (size_t)j * K) * P;
    g[0] = i < j ? r1[0] : i == j ? ((const R *)(w + sd))[i] : (R)0;
    if (P == 2) g[1] = i < j ? r1[1] : (R)0;
    if (i == 0 && j == 0) {
      const int *st = (const int *)(w + sst);
      ws.st[NX_SP_ST_OK] = st[NX_SP_ST_OK], ws.st[NX_SP_ST_EX] = st[NX_SP_ST_EX];
      *ws.ticket = 0;
    }
    if (i == 0) ws.tauq[j * P] = ws.taup[j * P] = (R)0;
    if (i == 0 && P == 2) ws.tauq[j * P + 1] = ws.taup[j * P + 1] = (R)0;
  }
}

#define XA(i, j) ws.xp[(size_t)(i) + (size_t)(j) * M]
#define YA(i, j) ws.yp[(size_t)(i) + (size_t)(j) * K]

/* For panel [j0] of [nbk] columns, i ≤ nbk: X's column p = i − 1, then
   column c = j0 + i brought up to date and its left reflector H = I −
   τ v vᴴ, v = g(c:M, c) with its unit stored, d[c] = β. A group a block
   of BW rows, a lane a row; the rows' products with row c − 1's
   reflector a warp a slice of the columns. */
template <class T> D void bd_col(ARGS, int j0, int nbk, int i) {
  typedef typename real_of<T>::R R;
  static SHARED R sh[NX_SP_THREADS / 32];
  static SHARED T sx[NX_SP_THREADS / 32][BW], xs[BW];
  const int c = j0 + i, k0 = c / BW, per = bd_blocks(M) - k0;
  const int lane = tid() % 32, warp = tid() / 32, nw = nthr() / 32;
  const bool small = is_small(nb * per);
  #pragma unroll 1
  for (int64_t q = bid_x(); q < nb * per; q += ngx()) {
    int64_t b = q;
    const int k = k0 + (int)split(b, per, small);
    const int64_t r = (int64_t)k * BW + lane;
    bd_ws<T> ws(wsp, b, M, K, gc);
    const bool in = warp == 0 && r >= c && r < M;
    if (i > 0) {
      /* X(r, p) = τ (g(r, c:K) u − V(r, 0:i) s₁ − X(r, 0:p) s₂), u =
         conj(g(c − 1, c:K)), its unit stored; s₁ and s₂ bd_row's. */
      const int p = i - 1;
      T y = elt<T>((R)0);
      if (r < M) {
        #pragma unroll 4
        for (int j = c + warp; j < K; j += nw) y += G(r, j) * conj(G(c - 1, j));
      }
      sx[warp][lane] = y;
      barrier();
      if (in) {
        y = sx[0][lane];
        #pragma unroll 1
        for (int w = 1; w < nw; w++) y += sx[w][lane];
        #pragma unroll 1
        for (int q = 0; q < i; q++)
          y -= G(r, j0 + q) * ws.tt[q] + (q < p ? XA(r, q) * ws.tt[NB + q] : elt<T>((R)0));
        XA(r, p) = ws.taup[c - 1] * y;
      }
    }
    if (i == nbk) continue;
    /* g(c:M, c) −= V(c:M, 0:i) conj(Y(c, 0:i))ᵀ + X(c:M, 0:i) U(0:i, c) */
    T x = elt<T>((R)0);
    if (in) {
      T y = G(r, c);
      #pragma unroll 4
      for (int q = 0; q < i; q++)
        y -= G(r, j0 + q) * conj(YA(c, q)) + XA(r, q) * G(j0 + q, c);
      if (r == c) ws.parts[0] = y, y = elt<T>((R)1);
      G(r, c) = y;
      if (r > c) x = y;
    }
    /* The block's sums of x over 2^e_k: squares, and products with V's
       and X's columns. */
    R big = bmax(fmax(fabs(re(x)), fabs(im(x))), sh);
    const R ek = big == 0 ? -(R)INFINITY : big - big == 0 ? (R)ilogb(big) : 0;
    if (warp == 0) xs[lane] = ek > -(R)INFINITY ? scaled(x, -(int)ek) : x;
    barrier();
    T *pk = ws.part(k);
    #pragma unroll 1
    for (int v = warp; v <= 2 * i; v += nw) {
      T a = elt<T>((R)0);
      if (r > c && r < M)
        a = v == 0 ? elt<T>(abs2(xs[lane]))
                   : conj(v <= i ? G(r, j0 + v - 1) : XA(r, v - 1 - i)) * xs[lane];
      a = warp_sum(a);
      if (lane == 0) pk[v == 0 ? 0 : v <= i ? v + 1 : v + 1 + NB - i] = a;
    }
    if (tid() == 0) pk[1] = elt<T>(ek);
    /* The last block makes the reflector, v, and t₁ = V(c:M, 0:i)ᴴ v,
       t₂ = X(c:M, 0:i)ᴴ v, v's first element 1. */
    if (per > 1 && !last_of(ws.ticket, per)) continue;
    barrier();
    const T *p0 = ws.part(k0);
    if (warp == 0) {
      const sp_refl<T> h = sp_reflector(ws.parts[0], p0, per, TP);
      if (lane == 0) *ws.h = h, ws.d[c] = h.beta, ws.tauq[c] = h.tau;
    }
    barrier();
    const sp_refl<T> h = *ws.h;
    sp_sums(p0, per, TP, 2 * i, [&](int v) { return 2 + (v < i ? v : NB + v - i); },
            [&](int v, T z) {
              ws.tt[v < i ? v : NB + v - i] =
                  conj(v < i ? G(c, j0 + v) : XA(c, v - i)) + h.of(z);
            });
    #pragma unroll 1
    for (int64_t q = c + 1 + tid(); q < M; q += nthr()) G(q, c) = h.v(G(q, c));
  }
}

/* For QR panel [j0] of [nbk] columns, i ≤ nbk: column c − 1's left
   reflector applied to its rows, then column c = j0 + i brought up to
   date and its reflector H = I − τ v vᴴ, v = g(c:M, c) with its unit
   stored, d[c] = β; R's row c of the panel's later columns, and their
   rows i of Y. bd_col's, with no right reflectors and so no X: a group
   a block of bd_rows(M) rows, BW at a time, at most NX_SP_GROUPS blocks,
   each applying column c − 1's v to its own rows, where bd_col's last
   block applies it to all M. Columns past the panel take its block
   reflector after it (svd_large). */
template <class T> D void bd_qr(ARGS, int j0, int nbk, int i) {
  typedef typename real_of<T>::R R;
  static SHARED R sh[NX_SP_THREADS / 32];
  static SHARED T xs[BW], acc[NB];
  const int c = j0 + i, rb = bd_rows(M);
  const int k0 = (i > 0 ? c - 1 : c) / rb, per = bd_blocks(M, rb) - k0;
  const int lane = tid() % 32, warp = tid() / 32, nw = nthr() / 32;
  const bool small = is_small(nb * per);
  #pragma unroll 1
  for (int64_t q = bid_x(); q < nb * per; q += ngx()) {
    int64_t b = q;
    const int k = k0 + (int)split(b, per, small);
    const int64_t r0 = (int64_t)k * rb, r1 = r0 + rb < M ? r0 + rb : M;
    bd_ws<T> ws(wsp, b, M, K, gc);
    if (i > 0) {
      const sp_refl<T> hp = *ws.h;
      #pragma unroll 1
      for (int64_t r = (r0 > c ? r0 : c) + tid(); r < r1; r += nthr())
        G(r, c - 1) = hp.v(G(r, c - 1));
      barrier();
    }
    if (i == nbk) continue;
    /* g(c:M, c) −= V(c:M, 0:i) conj(Y(c, 0:i))ᵀ */
    R big = 0;
    #pragma unroll 1
    for (int64_t r = (r0 > c ? r0 : c) + tid(); r < r1; r += nthr()) {
      T y = G(r, c);
      #pragma unroll 4
      for (int q = 0; q < i; q++) y -= G(r, j0 + q) * conj(YA(c, q));
      if (r == c) ws.parts[0] = y, y = elt<T>((R)1);
      else big = fmax(big, fmax(fabs(re(y)), fabs(im(y))));
      G(r, c) = y;
    }
    /* The block's sums of x = g(c+1:M, c) over 2^e_k, BW rows at a
       time: its squares, and its products with V's columns and the
       panel's later columns, a warp a sum. */
    big = bmax(big, sh);
    const R ek = big == 0 ? -(R)INFINITY : big - big == 0 ? (R)ilogb(big) : 0;
    #pragma unroll 1
    for (int64_t rc = r0; rc < r1; rc += BW) {
      const int64_t r = rc + lane;
      barrier();
      if (warp == 0) {
        const T x = r > c && r < r1 ? G(r, c) : elt<T>((R)0);
        xs[lane] = ek > -(R)INFINITY ? scaled(x, -(int)ek) : x;
      }
      barrier();
      #pragma unroll 1
      for (int v = warp; v < nbk; v += nw) {
        T a = elt<T>((R)0);
        if (r > c && r < r1)
          a = v == 0 ? elt<T>(abs2(xs[lane])) : conj(G(r, j0 + v - (v <= i))) * xs[lane];
        a = warp_sum(a);
        if (lane == 0) acc[v] = rc > r0 ? acc[v] + a : a;
      }
    }
    barrier();
    T *pk = ws.part(k);
    #pragma unroll 1
    for (int v = tid(); v < nbk; v += nthr()) pk[v == 0 ? 0 : v + 1] = acc[v];
    if (tid() == 0) pk[1] = elt<T>(ek);
    /* The last block makes the reflector, t = V(c:M, 0:i)ᴴ v, Y(j, i) = τ
       (g(c:M, j)ᴴ v − Y(j, 0:i) t) for the panel's later columns j, and
       g(c, j) −= V(c, 0:i+1) conj(Y(j, 0:i+1)), V(c, i) = 1. */
    if (per > 1 && !last_of(ws.ticket, per)) continue;
    barrier();
    const T *p0 = ws.part(k0);
    if (warp == 0) {
      const sp_refl<T> h = sp_reflector(ws.parts[0], p0, per, TP);
      if (lane == 0) *ws.h = h, ws.d[c] = h.beta, ws.tauq[c] = h.tau;
    }
    barrier();
    const sp_refl<T> h = *ws.h;
    sp_sums(p0, per, TP, i, [&](int v) { return 2 + v; },
            [&](int v, T z) { ws.tt[v] = conj(G(c, j0 + v)) + h.of(z); });
    barrier();
    sp_sums(p0, per, TP, j0 + nbk - c - 1, [&](int v) { return 2 + i + v; },
            [&](int v, T z) {
              const int j = c + 1 + v;
              const T gcj = G(c, j);
              T y = conj(gcj) + h.of(z), w = elt<T>((R)0);
              #pragma unroll 1
              for (int q = 0; q < i; q++)
                y -= YA(j, q) * ws.tt[q], w += G(c, j0 + q) * conj(YA(j, q));
              y = h.tau * y;
              YA(j, i) = y;
              G(c, j) = gcj - (w + conj(y));
            });
  }
}

/* For row c = j0 + i: Y(c+1:K, i) = τ (g(c:M, c+1:K)ᴴ v − Y(c+1:K, 0:i)
   t₁ − U(0:i, c+1:K)ᴴ t₂), U(q, j) = g(j0 + q, j); then the row brought
   up to date and its right reflector G = I − τ u uᴴ, u over its
   conjugate, conj(u) stored with its unit, e[c] = β. A group a block of
   BW columns, a warp a column. */
template <class T> D void bd_row(ARGS, int j0, int i) {
  typedef typename real_of<T>::R R;
  static SHARED R sh[NX_SP_THREADS / 32];
  static SHARED T zs[BW];
  const int c = j0 + i, k0 = (c + 1) / BW, per = bd_blocks(K) - k0;
  const int lane = tid() % 32, warp = tid() / 32, nw = nthr() / 32;
  const bool small = is_small(nb * per);
  #pragma unroll 1
  for (int64_t q = bid_x(); q < nb * per; q += ngx()) {
    int64_t b = q;
    const int k = k0 + (int)split(b, per, small);
    bd_ws<T> ws(wsp, b, M, K, gc);
    #pragma unroll 1
    for (int jj = warp; jj < BW; jj += nw) {
      const int j = k * BW + jj;
      if (j <= c || j >= K) {
        if (lane == 0) zs[jj] = elt<T>((R)0);
        continue;
      }
      const T gcj = G(c, j);
      T y = elt<T>((R)0);
      #pragma unroll 4
      for (int64_t r = c + lane; r < M; r += 32) y += conj(G(r, j)) * G(r, c);
      #pragma unroll 1
      for (int q = lane; q < i; q += 32)
        y -= YA(j, q) * ws.tt[q] + conj(G(j0 + q, j)) * ws.tt[NB + q];
      y = ws.tauq[c] * warp_sum(y);
      /* g(c, j) −= V(c, 0:i+1) conj(Y(j, 0:i+1)) + X(c, 0:i) U(0:i, j),
         V(c, i) = 1. */
      T z = elt<T>((R)0);
      #pragma unroll 1
      for (int q = lane; q < i; q += 32)
        z += G(c, j0 + q) * conj(YA(j, q)) + XA(c, q) * G(j0 + q, j);
      z = conj(gcj - (warp_sum(z) + conj(y)));
      if (lane == 0) {
        YA(j, i) = y;
        if (j == c + 1) ws.parts[0] = z, G(c, j) = elt<T>((R)1);
        else G(c, j) = conj(z);
        zs[jj] = j > c + 1 ? z : elt<T>((R)0);
      }
    }
    /* The block's sums of x = conj(g(c, c+2:K)) over 2^e_k: squares, and
       products with Y's columns and U's rows. */
    barrier();
    const T x = tid() < BW ? zs[tid()] : elt<T>((R)0);
    R big = bmax(fmax(fabs(re(x)), fabs(im(x))), sh);
    const R ek = big == 0 ? -(R)INFINITY : big - big == 0 ? (R)ilogb(big) : 0;
    if (tid() < BW && ek > -(R)INFINITY) zs[tid()] = scaled(x, -(int)ek);
    barrier();
    const int j = k * BW + lane;
    T *pk = ws.part(k);
    #pragma unroll 1
    for (int v = warp; v <= 2 * i + 1; v += nw) {
      T a = elt<T>((R)0);
      if (j > c + 1 && j < K)
        a = v == 0 ? elt<T>(abs2(zs[lane]))
            : v <= i + 1 ? conj(YA(j, v - 1)) * zs[lane]
                         : G(j0 + v - i - 2, j) * zs[lane];
      a = warp_sum(a);
      if (lane == 0) pk[v == 0 ? 0 : v <= i + 1 ? v + 1 : v + NB - i] = a;
    }
    if (tid() == 0) pk[1] = elt<T>(ek);
    /* The last block makes the reflector, u, and s₁ = Y(c+1:K, 0:i+1)ᴴ
       u, s₂ = U(0:i, c+1:K) u, u's first element 1. */
    if (per > 1 && !last_of(ws.ticket, per)) continue;
    barrier();
    const T *p0 = ws.part(k0);
    if (warp == 0) {
      const sp_refl<T> h = sp_reflector(ws.parts[0], p0, per, TP);
      if (lane == 0) *ws.h = h, ws.e[c] = h.beta, ws.taup[c] = h.tau;
    }
    barrier();
    const sp_refl<T> h = *ws.h;
    sp_sums(p0, per, TP, 2 * i + 1, [&](int v) { return 2 + (v <= i ? v : NB + v - i - 1); },
            [&](int v, T z) {
              if (v <= i) ws.tt[v] = conj(YA(c + 1, v)) + h.of(z);
              else ws.tt[NB + v - i - 1] = G(j0 + v - i - 1, c + 1) + h.of(z);
            });
    #pragma unroll 1
    for (int j = c + 2 + tid(); j < K; j += nthr()) G(c, j) = conj(h.v(conj(G(c, j))));
  }
}

#undef XA
#undef YA

/* The Golub-Kahan tridiagonal of B for bisection: zero diagonal and
   d0, e0, d1, … below it, 2K of each per matrix. */
template <class T>
NOINLINE void bd_tgk(ARGS, typename real_of<T>::R *dt, typename real_of<T>::R *et,
                                    int t) {
  const int n2 = 2 * K;
  const bool small = is_small(nb * n2);
  #pragma unroll 1
  for (int64_t q = (int64_t)bid_x() * nthr() + tid();
       q < nb * n2; q += (int64_t)ngx() * nthr()) {
    int64_t b = q;
    int i = (int)split(b, n2, small);
    bd_ws<T> ws(wsp, b, M, K, gc, t);
    dt[q] = 0;
    et[q] = i % 2 == 0 ? ws.d[i / 2] : i / 2 < K - 1 ? ws.e[i / 2] : 0;
  }
}

/* The values alone: σ_j the eigenvalue K − 1 − j above K of the
   Golub-Kahan matrix, from [lam] (ascending, K per matrix). */
template <class T>
NOINLINE void bd_values(ARGS, const typename real_of<T>::R *lam,
                 typename real_of<T>::R *s, int t) {
  typedef typename real_of<T>::R R;
  #pragma unroll 1
  for (int64_t q = (int64_t)bid_x() * nthr() + tid(); q < nb * K;
       q += (int64_t)ngx() * nthr()) {
    int64_t b = q / K;
    int j = (int)(q % K);
    bd_ws<T> ws(wsp, b, M, K, gc, t);
    R x = fmax(lam[b * K + K - 1 - j], (R)0);
    s[q] = ws.st[NX_SP_ST_OK] ? ldexp(x, -ws.st[NX_SP_ST_EX]) + (R)0 : (R)NAN;
  }
}

/* xBDSQR's tolerance factor: u^(-1/8) clamped to [10, 100]. */
template <class R> D R tolmul() {
  return sizeof(R) == 4 ? (R)10 : (R)0x1.8ace5422aa0dbp+6;
}

/* The singular values [smin] ≤ [smax] of [f g; 0 h] (xLAS2). */
template <class R> D void las2(R f, R g, R h, R *smin, R *smax) {
  R fa = fabs(f), ga = fabs(g), ha = fabs(h);
  R mn = fmin(fa, ha), mx = fmax(fa, ha);
  if (mn == 0) {
    R lo = fmin(mx, ga), hi = fmax(mx, ga);
    *smin = 0;
    *smax = mx == 0 ? ga : hi * sqrt(1 + (lo / hi) * (lo / hi));
    return;
  }
  if (ga < mx) {
    R as = 1 + mn / mx, at = (mx - mn) / mx, au = (ga / mx) * (ga / mx);
    R c = 2 / (sqrt(as * as + au) + sqrt(at * at + au));
    *smin = mn * c;
    *smax = mx / c;
    return;
  }
  R au = mx / ga;
  if (au == 0) {
    *smin = (mn * mx) / ga;
    *smax = ga;
    return;
  }
  R as = 1 + mn / mx, at = (mx - mn) / mx;
  R c = 1 / (sqrt(1 + (as * au) * (as * au)) + sqrt(1 + (at * au) * (at * au)));
  *smin = 2 * ((mn * c) * au);
  *smax = ga / (c + c);
}

/* The SVD of [f g; 0 h] and its rotations (xLASV2). */
template <class R>
D void lasv2(R f, R g, R h, R *smin, R *smax, R *sr, R *cr, R *sl, R *cl) {
  const R eps = lim<R>::eps();
  R ft = f, fa = fabs(f), ht = h, ha = fabs(h), gt = g, ga = fabs(g);
  int pmax = 1;
  bool swap = ha > fa;
  if (swap) {
    pmax = 3;
    ft = h;
    ht = f;
    fa = fabs(h);
    ha = fabs(f);
  }
  R mn = ha, mx = fa, clt = 1, crt = 1, slt = 0, srt = 0;
  if (ga != 0 && ga > fa && fa / ga < eps) {
    pmax = 2;
    mx = ga;
    mn = ha > 1 ? fa / (ga / ha) : (fa / ga) * ha;
    slt = ht / gt;
    srt = 1;
    crt = ft / gt;
  } else if (ga != 0) {
    if (ga > fa) pmax = 2;
    R dd = fa - ha, l = dd == fa ? 1 : dd / fa, m = gt / ft, t = 2 - l;
    R mm = m * m, s = sqrt(t * t + mm);
    R r = l == 0 ? fabs(m) : sqrt(l * l + mm), a = (s + r) / 2;
    mn = ha / a;
    mx = fa * a;
    if (mm != 0)
      t = (m / (s + t) + m / (r + l)) * (1 + a);
    else if (l == 0)
      t = copysign((R)2, ft) * copysign((R)1, gt);
    else
      t = gt / copysign(dd, ft) + m / t;
    l = sqrt(t * t + 4);
    crt = 2 / l;
    srt = t / l;
    clt = (crt + srt * m) / a;
    slt = (ht / ft) * srt / a;
  }
  *cl = swap ? srt : clt;
  *sl = swap ? crt : slt;
  *cr = swap ? slt : crt;
  *sr = swap ? clt : srt;
  R sg = pmax == 1   ? copysign((R)1, *cr) * copysign((R)1, *cl) * copysign((R)1, f)
         : pmax == 2 ? copysign((R)1, *sr) * copysign((R)1, *cl) * copysign((R)1, g)
                     : copysign((R)1, *sr) * copysign((R)1, *sl) * copysign((R)1, h);
  *smax = copysign(mx, sg);
  *smin = copysign(mn, sg * copysign((R)1, f) * copysign((R)1, h));
}

/* c, s, r with [c s; −s c] [f; g] = [r; 0] (xLARTG). */
template <class R> D void lartg(R f, R g, R *c, R *s, R *r) {
  const R tiny = lim<R>::tiny();
  const R lo = sqrt(tiny), hi = sqrt((1 / tiny) / 2);
  R af = fabs(f), ag = fabs(g);
  if (g == 0) {
    *c = 1;
    *s = 0;
    *r = f;
    return;
  }
  if (f == 0) {
    *c = 0;
    *s = g < 0 ? -1 : 1;
    *r = ag;
    return;
  }
  R u = 1;
  if (!(af > lo && af < hi && ag > lo && ag < hi)) {
    u = fmin(fmax(fmax(af, ag), tiny), 1 / tiny);
    f /= u;
    g /= u;
  }
  R h = sqrt(f * f + g * g), rr = f < 0 ? -h : h;
  *c = fabs(f) / h;
  *s = g / rr;
  *r = rr * u;
}

/* The QR iteration's start: U_B = V_B = I, the threshold below which an
   e is negligible (xBDSQR). One block per matrix. */
template <class T> NOINLINE void bd_ginit(ARGS, int t) {
  typedef typename real_of<T>::R R;
  const R eps = lim<R>::eps(), tiny = lim<R>::tiny();
  #pragma unroll 1
  for (int64_t b = bid_x(); b < nb; b += ngx()) {
    bd_ws<T> ws(wsp, b, M, K, gc, t);
    #pragma unroll 1
    for (size_t k = tid(); k < (size_t)K * K; k += nthr())
      ws.ub[k] = ws.vb[k] = (R)(k % (K + 1) == 0);
    if (tid()) continue;
    const R *d = ws.d, *e = ws.e;
    R tol = tolmul<R>() * eps, sminoa = fabs(d[0]), mu = sminoa;
    #pragma unroll 1
    for (int i = 1; i < K && sminoa != 0; i++) {
      mu = fabs(d[i]) * (mu / (mu + fabs(e[i - 1])));
      sminoa = fmin(mu, sminoa);
    }
    sminoa /= sqrt((R)K);
    R thresh = fmax(tol * sminoa, 6 * ((R)K * ((R)K * tiny)));
    ws.sc[0] = thresh;
    ws.sc[1] = tol;
    int *st = ws.st;
    st[NX_SP_ST_M] = K - 1;
    st[NX_SP_ST_ITER] = -1;
    st[NX_SP_ST_SWEEPS] = 0;
    st[NX_SP_ST_OLDLL] = -1;
    st[NX_SP_ST_OLDM] = -1;
    st[NX_SP_ST_DONE] = K <= 1 || !st[NX_SP_ST_OK];
    st[NX_SP_ST_FAIL] = 0;
    st[NX_SP_ST_NSW] = 0;
  }
}

/* Generate: xBDSQR's sweeps on B, each chasing its bulge down, recorded
   (rotations at k in [ll, m) of the right, then left, factor), until the
   records are full or B is diagonal; a sweep records a rotation at least,
   so the sweeps fit as the records do. A matrix fails past [l] K²
   rotations, l 6 but in tests (NX_SP_ROTATIONS). One block per matrix,
   its thread 0 working; the state carries over to the next launch. */
template <class T> D void bd_gen(ARGS, int l) {
  typedef typename real_of<T>::R R;
  const R eps = lim<R>::eps();
  /* d and e in shared memory where they fit: the iteration is one
     dependent chain, and each step reads them. */
  extern SHARED __attribute__((aligned(16))) unsigned char smem[];
  const bool fits = 2 * (size_t)K * sizeof(R) <= 48 * 1024;
  #pragma unroll 1
  for (int64_t b = bid_x(); b < nb; b += ngx()) {
    if (tid()) continue;
    bd_ws<T> ws(wsp, b, M, K, gc);
    int *st = ws.st;
    st[NX_SP_ST_NSW] = 0;
    if (st[NX_SP_ST_DONE]) continue;
    R *d = ws.d, *e = ws.e, *rec = ws.rec;
    if (fits) {
      d = (R *)smem;
      e = d + K;
      for (int i = 0; i < K; i++) d[i] = ws.d[i], e[i] = ws.e[i];
    }
    const R thresh = ws.sc[0], tol = ws.sc[1];
    int m = st[NX_SP_ST_M], iter = st[NX_SP_ST_ITER], sweeps = st[NX_SP_ST_SWEEPS],
        oldll = st[NX_SP_ST_OLDLL], oldm = st[NX_SP_ST_OLDM];
    int nsw = 0, nrec = 0;
    const int maxit = sp_rotations(l) * K;
    bool full = false, fail = false;
    while (m > 0) {
      if (iter >= K) {
        iter -= K;
        if (++sweeps >= maxit) {
          fail = true;
          break;
        }
      }
      R smax = fabs(d[m]);
      int ll = m - 1;
      #pragma unroll 1
      for (; ll >= 0; ll--) {
        R abss = fabs(d[ll]), abse = fabs(e[ll]);
        if (abse <= thresh) break;
        smax = fmax(smax, fmax(abss, abse));
      }
      if (ll >= 0) {
        e[ll] = 0;
        if (ll == m - 1) {
          m--;
          continue;
        }
      }
      ll++;
      if (nrec + (m - ll) > ws.cap) {
        full = true;
        break;
      }
      int *sw = ws.sw + 3 * nsw;
      if (ll == m - 1) {
        R smin, sx, sr, cr, sl, cl;
        lasv2(d[m - 1], e[m - 1], d[m], &smin, &sx, &sr, &cr, &sl, &cl);
        d[m - 1] = sx;
        e[m - 1] = 0;
        d[m] = smin;
        sw[0] = m - 1, sw[1] = m, sw[2] = nrec;
        R *r4 = rec + 4 * (size_t)nrec;
        r4[0] = cr, r4[1] = sr, r4[2] = cl, r4[3] = sl;
        nrec++, nsw++;
        m -= 2;
        continue;
      }
      if (fabs(e[m - 1]) <= tol * fabs(d[m])) {
        e[m - 1] = 0;
        continue;
      }
      bool split = false;
      R mu = fabs(d[ll]), smin = mu;
      #pragma unroll 1
      for (int l = ll; l < m; l++) {
        if (fabs(e[l]) <= tol * mu) {
          e[l] = 0;
          split = true;
          break;
        }
        mu = fabs(d[l + 1]) * (mu / (mu + fabs(e[l])));
        smin = fmin(mu, smin);
      }
      if (split) continue;
      oldll = ll;
      oldm = m;
      R shift = 0, lm = fmax(eps, (R)0.01 * tol);
      if (!((R)K * tol * (smin / smax) <= lm)) {
        R sll = fabs(d[ll]), r;
        las2(d[m - 1], e[m - 1], d[m], &shift, &r);
        if (sll > 0 && (shift / sll) * (shift / sll) < eps) shift = 0;
      }
      iter += m - ll;
      sw[0] = ll, sw[1] = m, sw[2] = nrec;
      R *r4 = rec + 4 * (size_t)nrec;
      R cs = 1, sn = 0, ocs = 1, osn = 0, r, f, g;
      if (shift == 0) {
        #pragma unroll 1
        for (int i = ll; i < m; i++, r4 += 4) {
          lartg(d[i] * cs, e[i], &cs, &sn, &r);
          if (i > ll) e[i - 1] = osn * r;
          lartg(ocs * r, d[i + 1] * sn, &ocs, &osn, &d[i]);
          r4[0] = cs, r4[1] = sn, r4[2] = ocs, r4[3] = osn;
        }
        R h = d[m] * cs;
        d[m] = h * ocs;
        e[m - 1] = h * osn;
      } else {
        f = (fabs(d[ll]) - shift) * (copysign((R)1, d[ll]) + shift / d[ll]);
        g = e[ll];
        #pragma unroll 1
        for (int i = ll; i < m; i++, r4 += 4) {
          lartg(f, g, &cs, &sn, &r);
          if (i > ll) e[i - 1] = r;
          f = cs * d[i] + sn * e[i];
          e[i] = cs * e[i] - sn * d[i];
          g = sn * d[i + 1];
          d[i + 1] = cs * d[i + 1];
          lartg(f, g, &ocs, &osn, &r);
          d[i] = r;
          f = ocs * e[i] + osn * d[i + 1];
          d[i + 1] = ocs * d[i + 1] - osn * e[i];
          if (i < m - 1) {
            g = osn * e[i + 1];
            e[i + 1] = ocs * e[i + 1];
          }
          r4[0] = cs, r4[1] = sn, r4[2] = ocs, r4[3] = osn;
        }
        e[m - 1] = f;
      }
      nrec += m - ll;
      nsw++;
      if (fabs(e[m - 1]) <= thresh) e[m - 1] = 0;
    }
    if (fits)
      for (int i = 0; i < K; i++) ws.d[i] = d[i], ws.e[i] = e[i];
    st[NX_SP_ST_M] = m, st[NX_SP_ST_ITER] = iter, st[NX_SP_ST_SWEEPS] = sweeps;
    st[NX_SP_ST_OLDLL] = oldll, st[NX_SP_ST_OLDM] = oldm;
    st[NX_SP_ST_NSW] = nsw;
    st[NX_SP_ST_FAIL] |= fail;
    st[NX_SP_ST_DONE] = fail || !full;
  }
}

/* Apply: the recorded sweeps to U_B's rows (left rotations) and V_B's
   (right), a thread per row of either, S sweeps per pass in a wavefront:
   at stage t sweep s rotates columns t − s and t − s + 1, so that a row's
   S + 1 columns in flight stay in registers and each column is read and
   written once a pass. */
template <class T> NOINLINE void bd_apply(ARGS, int t) {
  typedef typename real_of<T>::R R;
  const int64_t rows = 2 * (int64_t)K;
  const bool small = is_small(nb * rows);
  #pragma unroll 1
  for (int64_t q = (int64_t)bid_x() * nthr() + tid();
       q < nb * rows; q += (int64_t)ngx() * nthr()) {
    int64_t b = q;
    int r = (int)split(b, rows, small), side = r >= K;
    r -= side * K;
    bd_ws<T> ws(wsp, b, M, K, gc, t);
    const int nsw = ws.st[NX_SP_ST_NSW];
    R *x = (side ? ws.vb : ws.ub) + r;
    const R *rec = ws.rec + (side ? 0 : 2);
    #pragma unroll 1
    for (int g0 = 0; g0 < nsw; g0 += S) {
      const int ns = min(S, nsw - g0);
      int ll[S], mm[S], off[S], lo = K, hi = 0;
#pragma unroll
      for (int s = 0; s < S; s++) {
        ll[s] = s < ns ? ws.sw[3 * (g0 + s)] : 0;
        mm[s] = s < ns ? ws.sw[3 * (g0 + s) + 1] : 0;
        off[s] = s < ns ? ws.sw[3 * (g0 + s) + 2] : 0;
        if (s < ns) lo = min(lo, ll[s]), hi = max(hi, mm[s]);
      }
      R w[S + 1];
#pragma unroll
      for (int j = 0; j <= S; j++) w[j] = 0;
      w[S - 1] = x[(size_t)lo * K];
      #pragma unroll 1
      for (int t = lo; t <= hi + S - 1; t++) {
        w[S] = t + 1 <= hi ? x[(size_t)(t + 1) * K] : (R)0;
#pragma unroll
        for (int s = 0; s < S; s++) {
          int k = t - s;
          if (s < ns && k >= ll[s] && k < mm[s]) {
            const R *c2 = rec + 4 * (size_t)(off[s] + k - ll[s]);
            R c = c2[0], sn = c2[1], a0 = w[S - 1 - s], a1 = w[S - s];
            w[S - 1 - s] = c * a0 + sn * a1;
            w[S - s] = c * a1 - sn * a0;
          }
        }
        int col = t - S + 1;
        if (col >= lo) x[(size_t)col * K] = w[0];
#pragma unroll
        for (int j = 0; j < S; j++) w[j] = w[j + 1];
      }
    }
  }
}

/* X = [U_B 0; 0 I] (M × gc) and Y = V_B, in T, for the reflectors. */
template <class R> NOINLINE void bd_xinit(ARGS, int P) {
  const int64_t per = (int64_t)M * gc + (int64_t)K * K;
  const bool small = is_small(nb * per);
  #pragma unroll 1
  for (int64_t q = (int64_t)bid_x() * nthr() + tid(); q < nb * per;
       q += (int64_t)ngx() * nthr()) {
    int64_t b = q;
    int64_t k = split(b, per, small);
    bd_ws<R> ws(wsp, b, M, K, gc, P * sizeof(R));
    R *x;
    if (k < (int64_t)M * gc) {
      int64_t col = k;
      const int64_t i = split(col, M, small);
      const int j = (int)col;
      x = ws.x + k * P;
      x[0] = i < K && j < K ? ws.ub[i + (size_t)j * K] : (R)(i == j);
    } else {
      k -= (int64_t)M * gc;
      x = ws.y + k * P;
      x[0] = ws.vb[k];
    }
    if (P == 2) x[1] = 0;
  }
}

/* X = [X₂; E] (M × gc), E the identity's rows past K, Y, d and the
   status from the K × K problem's workspace at [src], [sper] bytes a
   matrix, its X, Y, d and st at bytes [sx], [sy], [sd] and [sst]: R's
   vectors, for Q's reflectors to take X to a's. */
template <class R>
NOINLINE void bd_lift(ARGS, const char *src, int64_t sper, int64_t sx, int64_t sy, int64_t sd,
                      int64_t sst, int P) {
  const int64_t nx = (int64_t)M * gc, ny = (int64_t)K * K;
  const int64_t per = nx + ny + K + NX_SP_ST_WORDS;
  const bool small = is_small(nb * per);
  #pragma unroll 1
  for (int64_t q = (int64_t)bid_x() * nthr() + tid(); q < nb * per;
       q += (int64_t)ngx() * nthr()) {
    int64_t b = q;
    int64_t k = split(b, per, small);
    bd_ws<R> ws(wsp, b, M, K, gc, P * sizeof(R));
    const char *w = src + b * sper;
    if (k < nx) {
      int64_t col = k;
      const int64_t i = split(col, M, small);
      R *x = ws.x + k * P;
      const R *x2 = (const R *)(w + sx) + (i + (size_t)col * K) * P;
      x[0] = i < K ? x2[0] : (R)(i == col);
      if (P == 2) x[1] = i < K ? x2[1] : (R)0;
    } else if ((k -= nx) < ny) {
      const R *y2 = (const R *)(w + sy) + k * P;
      ws.y[k * P] = y2[0];
      if (P == 2) ws.y[k * P + 1] = y2[1];
    } else if ((k -= ny) < K) {
      ws.d[k] = ((const R *)(w + sd))[k];
    } else {
      k -= K;
      ws.st[k] = ((const int *)(w + sst))[k];
    }
  }
}

/* The panel's reflectors, zeros above their units, row-major into Vc:
   side 0 the left ones (rows j0…M), side 1 the right ones (rows
   j0+1…K), g holding their conjugates. */
template <class R> NOINLINE void bd_vcopy(ARGS, int j0, int nbk, int side, int P) {
  const int64_t rows = side ? K - j0 - 1 : M - j0;
  const int64_t per = rows * nbk;
  const bool small = is_small(nb * per);
  #pragma unroll 1
  for (int64_t q = (int64_t)bid_x() * nthr() + tid(); q < nb * per;
       q += (int64_t)ngx() * nthr()) {
    int64_t b = q;
    const int64_t k = split(b, per, small);
    int64_t row = k;
    const int c = j0 + (int)split(row, nbk, small);
    bd_ws<R> ws(wsp, b, M, K, gc, P * sizeof(R));
    /* The reflector's element (r, c) and where it lies in g. */
    int64_t r, at;
    if (!side) {
      r = j0 + row;
      at = r + (size_t)c * M;
    } else {
      r = j0 + row;
      at = c + (size_t)(r + 1) * M;
    }
    R *v = ws.vc + k * P;
    v[0] = r < c ? (R)0 : r == c ? (R)1 : ws.g[at * P];
    if (P == 2) v[1] = r <= c ? (R)0 : side ? -ws.g[at * P + 1] : ws.g[at * P + 1];
  }
}

/* The order: singular values |d| descending, ties by index, rank and its
   inverse into the records (spent by now), as ints. */
template <class T> NOINLINE void bd_rank(ARGS, int t) {
  const bool small = is_small(nb * K);
  #pragma unroll 1
  for (int64_t q = (int64_t)bid_x() * nthr() + tid(); q < nb * K;
       q += (int64_t)ngx() * nthr()) {
    int64_t b = q;
    int j = (int)split(b, K, small);
    typedef typename bd_ws<T>::R R;
    bd_ws<T> ws(wsp, b, M, K, gc, t);
    /* NaN ranks last, by index: the ranks stay a permutation, so bd_out
       writes every s of a failed matrix. */
    int rank = 0;
    const R dj = fabs(ws.d[j]);
    const bool nan_j = dj != dj;
    #pragma unroll 1
    for (int i = 0; i < K; i++) {
      const R di = fabs(ws.d[i]);
      rank += di > dj || (di == dj && i < j) || (nan_j && (di == di || i < j));
    }
    int *ix = (int *)ws.rec;
    ix[j] = rank;
    ix[K + rank] = j;
  }
}

/* s, u and vh: tall, u = X and vh = Yᴴ; wide, u = Y and vh = Xᴴ, columns
   of X and Y in the order, Y's signed by d's; NaN for a flagged, failed
   or unfinished matrix. */
template <class R>
NOINLINE void bd_out(ARGS, R *s, R *u, R *vh, int64_t m, int64_t n, int uc, int vr,
                                    int P) {
  const bool wide = m < n;
  const int64_t nu = (int64_t)m * uc, nv = (int64_t)vr * n, per = K + nu + nv;
  const bool small = is_small(nb * per);
  #pragma unroll 1
  for (int64_t q = (int64_t)bid_x() * nthr() + tid(); q < nb * per;
       q += (int64_t)ngx() * nthr()) {
    int64_t b = q;
    int64_t k = split(b, per, small);
    bd_ws<R> ws(wsp, b, M, K, gc, P * sizeof(R));
    const int *ix = (const int *)ws.rec, *inv = ix + K;
    const bool ok =
        ws.st[NX_SP_ST_OK] && !ws.st[NX_SP_ST_FAIL] && ws.st[NX_SP_ST_DONE];
    auto xcol = [&](int j) { return j < K ? inv[j] : j; };
    auto sgn = [&](int j) { return ws.d[j] < 0 ? (R)-1 : (R)1; };
    if (k < K) {
      s[b * K + ix[k]] =
          ok ? ldexp(fabs(ws.d[k]), -ws.st[NX_SP_ST_EX]) + (R)0 : (R)NAN;
      continue;
    }
    k -= K;
    /* The element of X or Y at [at], conjugated under [cj], times [sg]
       as the product of two complex numbers is, sg's imaginary part 0. */
    const R *src;
    R *dst;
    bool cj, signed_;
    R sg = 1;
    if (k < nu) {
      int64_t i = k;
      const int j = (int)split(i, uc, small);
      dst = u + (b * nu + k) * P;
      cj = false;
      signed_ = wide;
      if (!wide) src = ws.x + (i + (size_t)xcol(j) * M) * P;
      else src = ws.y + (i + (size_t)inv[j] * K) * P, sg = sgn(inv[j]);
    } else {
      k -= nu;
      int64_t row = k;
      const int64_t j = split(row, n, small);
      const int i = (int)row;
      dst = vh + (b * nv + k) * P;
      cj = true;
      signed_ = !wide;
      if (!wide) src = ws.y + (j + (size_t)inv[i] * K) * P, sg = sgn(inv[i]);
      else src = ws.x + (j + (size_t)xcol(i) * M) * P;
    }
    if (!ok) {
      for (int p = 0; p < P; p++) dst[p] = (R)NAN;
      continue;
    }
    const R a = src[0], c = P == 2 ? (cj ? -src[1] : src[1]) : (R)0;
    if (!signed_) {
      dst[0] = a;
      if (P == 2) dst[1] = c;
    } else if (P == 1) {
      dst[0] = a * sg;
    } else {
      dst[0] = a * sg - c * (R)0;
      dst[1] = a * (R)0 + c * sg;
    }
  }
}

