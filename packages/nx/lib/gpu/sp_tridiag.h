/*---------------------------------------------------------------------------
   Copyright (c) 2026 The Raven authors. All rights reserved.
   SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*/

/* eigh past the small path: a = Q T Qᴴ with T real tridiagonal, as
   LAPACK's blocked xHETRD computes it (lower), then T's eigensystem
   (sp_stedc.h), then v = Q Z by the reflectors' blocks (xUNMTR's xLARFB).

   The reduction takes panels of NB columns (xLATRD), two launches a
   column c over every matrix: td_col, a group a block of TR rows,
   finishes W's previous column, brings c up to date with the panel's
   earlier reflectors and sums its parts, and its last block to finish
   makes c's reflector; td_hemv, a warp a row, makes W's column from the
   reflector's product with the trailing matrix, the step that reads the
   matrix once a column. The panel's trailing update is two products,
   A22 −= V Wᴴ + W Vᴴ, both triangles, so that the trailing matrix stays
   whole and td_hemv reads columns, contiguous.

   Matrices are column-major here, element (i, j) at x[i + j·n]. Every
   sum runs in a fixed order: a lane's in index order, a warp's by one
   shuffle tree, a block's over its warps in order, the blocks' in
   increasing order. */

#include "sp_block.h"

#define NB NX_SP_TNB
#define TR NX_SP_THREADS

/* A block's sums for column c: the squares of x's elements; its
   exponent; x's products with W's and V's columns. */
#define TP (2 * NB + 2)

template <class T> struct td_refl;
D int td_blocks(int n) { return (n + TR - 1) / TR; }

/* Workspace per matrix: A (n²), W (n × NB), Vc (n × NB, row-major), T
   and G (NB²), τ (n); d, e (R); flags ok and the scale's exponent; the
   column's α, then each block's sums (TP); wᴴv's terms (n); t₁ and t₂
   (2 NB); its reflector (64 bytes) and a ticket. */
template <class T> struct td_ws {
  typedef typename real_of<T>::R R;
  T *a, *w, *vc, *t, *g, *tau, *parts, *wv, *tt;
  R *d, *e;
  int *ok, *ex;
  td_refl<T> *h;
  uint32_t *ticket;
  /* [tb] an element's bytes: a step of parts alone takes its format's
     workspace as T = R, and every offset counts tb bytes an element, so
     that view finds each field where the format's own does. */
  D td_ws(void *base, int64_t b, int n, int tb = sizeof(T)) {
    size_t nn = (size_t)n * n;
    size_t per = sp_td_per(n, tb, sizeof(R));
    char *p = (char *)base + (size_t)b * per;
    a = (T *)p;
    w = (T *)(p += nn * tb);
    vc = (T *)(p += (size_t)n * NB * tb);
    t = (T *)(p += (size_t)n * NB * tb);
    g = (T *)(p += NB * NB * tb);
    tau = (T *)(p += NB * NB * tb);
    d = (R *)(p + (size_t)n * tb);
    e = d + n;
    ok = (int *)(e + n);
    ex = ok + 1;
    parts = (T *)(p = (char *)ok + 16);
    wv = (T *)(p += (1 + (size_t)td_blocks(n) * TP) * tb);
    tt = (T *)(p += (size_t)n * tb);
    h = (td_refl<T> *)(p += 2 * NB * tb);
    ticket = (uint32_t *)(p + 64);
  }
  /* Block k's sums. */
  D T *part(int k) const { return parts + 1 + (size_t)k * TP; }
};

/* Stage: the Hermitian matrix eigh reads (lower triangle, real diagonal)
   whole into A, scaled by a power of 2 into nx.cpu's range; a matrix
   that is not finite where read is staged as 0 and flagged. Two launches
   over stage_groups(n) groups a matrix, [scan] then the copy, each group
   a share of its rows, then of A's elements. */
template <class R>
NOINLINE void td_stage(const R *src, void *wsp, int64_t nb, int n, int scan, int P) {
  static SHARED R sh[256];
  const size_t nn = (size_t)n * n;
  const R eps = lim<R>::eps(), tiny = lim<R>::tiny();
  const R rmin = sqrt(tiny / (2 * eps)), rmax = 1 / rmin;
  const int groups = stage_groups(n);
  const size_t share = (nn + groups - 1) / groups;
  const bool sm = is_small(nb * groups);
  #pragma unroll 1
  for (int64_t q = bid_x(); q < nb * groups; q += ngx()) {
    int64_t b = q;
    const int s = (int)split(b, groups, sm);
    td_ws<R> ws(wsp, b, n, P * sizeof(R));
    const R *x = src + b * nn * P;
    R *pp = (R *)ws.parts;
    const size_t k0 = s * share, k1 = k0 + share < nn ? k0 + share : nn;
    if (scan) {
      R big = 0;
      #pragma unroll 1
      for (size_t k = k0 + tid(); k < k1; k += nthr()) {
        int i = (int)(k / n), j = (int)(k % n);
        if (j > i) continue;
        R re_ = x[k * P], im_ = i == j || P == 1 ? 0 : x[k * P + 1];
        big = fmax(big, fmax(finite_abs(re_), finite_abs(im_)));
      }
      big = bmax(big, sh);
      if (tid() == 0) pp[s] = big;
      continue;
    }
    const R big = stage_max(pp, groups, sh);
    const bool ok = big < (R)INFINITY;
    const int ex = scale_exp(big, rmin, rmax);
    #pragma unroll 1
    for (size_t k = k0 + tid(); k < k1; k += nthr()) {
      int i = (int)(k % n), j = (int)(k / n); /* column-major (i, j) */
      const R *v = x + (i >= j ? (size_t)i * n + j : (size_t)j * n + i) * P;
      R *a = ws.a + k * P;
      a[0] = ok ? scaled(v[0], ex) : (R)0;
      if (P == 2) a[1] = ok && i != j ? scaled(i > j ? v[1] : -v[1], ex) : (R)0;
    }
    if (s == 0 && tid() == 0) {
      ws.ok[0] = ok;
      ws.ex[0] = ex;
      *ws.ticket = 0;
    }
  }
}

/* Column c's reflector H = I − τ v vᴴ (xLARFG) from td_col's sums: α
   staged in parts[0], x = A(c+2:n, c), v = [1; (x p) s]. ‖x‖ =
   2^e √(Σ_k 2^2(e_k − e) q_k) (td_sum). β below safmin takes one scaling
   of x and α by p = 1 / safmin, which leaves it normal: β is at least
   the least subnormal number. */
template <class T> struct td_refl {
  typedef typename real_of<T>::R R;
  T tau, s;
  R p;
  int e;
  /* v's element past its first, from x's. */
  D T v(T x) const { return (x * p) * s; }
  /* Σ y v over v's elements past its first, from z = Σ y x 2^−e. */
  D T of(T z) const { return scaled(z * s, e); }
};

/* The blocks' sums for column c at [slot], each over 2^(m e_k), over
   2^(m e), e the largest e_k but at least the least normal number's: in
   one pass, the sum taken down as e grows. */
template <class T>
D T td_sum(const td_ws<T> &ws, int n, int c, int slot, int m, int &e) {
  typedef typename real_of<T>::R R;
  T z = elt<T>((R)0);
  e = ilogb(lim<R>::tiny());
  #pragma unroll 1
  for (int k = c / TR; k < td_blocks(n); k++) {
    const R ek = re(ws.part(k)[1]);
    const T y = ws.part(k)[slot];
    if (ek > e) z = scaled(z, m * (e - (int)ek)), e = (int)ek;
    if (ek > -(R)INFINITY) z += scaled(y, m * ((int)ek - e));
  }
  return z;
}

/* Column c's reflector, its β and τ stored. */
template <class T>
D td_refl<T> td_reflector(const td_ws<T> &ws, int n, int c) {
  typedef typename real_of<T>::R R;
  static_assert(sizeof(td_refl<T>) <= 64, "the workspace's reflector");
  const R sm = safmin<R>();
  td_refl<T> h = {elt<T>((R)0), elt<T>((R)1), (R)1, 0};
  R xnorm = sqrt(re(td_sum(ws, n, c, 0, 2, h.e)));
  xnorm = ldexp(xnorm, h.e);
  R ar = re(ws.parts[0]), ai = im(ws.parts[0]), beta = ar;
  if (xnorm != 0 || ai != 0) {
    beta = ar >= 0 ? -lapy3(ar, ai, xnorm) : lapy3(ar, ai, xnorm);
    if (fabs(beta) < sm) {
      h.p = 1 / sm, h.e += ilogb(h.p), ar *= h.p, ai *= h.p, xnorm *= h.p;
      beta = ar >= 0 ? -lapy3(ar, ai, xnorm) : lapy3(ar, ai, xnorm);
    }
    h.tau = elt<T>((beta - ar) / beta, -(ai / beta));
    h.s = cdiv(elt<T>((R)1), elt<T>(ar - beta, ai));
    beta /= h.p;
  }
  ws.e[c] = beta, ws.tau[c] = h.tau;
  return h;
}

/* For panel [j0] of [nbk] columns: finish W's column i − 1, then bring
   column c = j0 + i up to date and sum its parts, where i < nbk. A group
   a block of TR rows, a thread a row. */
template <class T>
D void td_col(void *wsp, int64_t nb, int n, int j0, int nbk, int i) {
  typedef typename real_of<T>::R R;
  static SHARED R sh[TR];
  static SHARED T wc[NB], vc[NB], xs[TR], sw[TR / 32];
  const int c = j0 + i, k0 = c / TR, per = td_blocks(n) - k0;
  const int t = tid(), lane = t % 32, warp = t / 32, nw = nthr() / 32;
  const bool small = is_small(nb * per);
  #pragma unroll 1
  for (int64_t g = bid_x(); g < nb * per; g += ngx()) {
    int64_t b = g;
    const int k = k0 + (int)split(b, per, small), r = k * TR + t;
    td_ws<T> ws(wsp, b, n);
    T *a = ws.a, *w = ws.w;
    if (i > 0) {
      /* W's column p = i − 1 of reflector cp: w += −½ τ (wᴴv) v, wᴴv
         summed from the w td_hemv rounded, by every group alike. α from
         y₀ᴴv − 2Re(t₁ᴴt₂) needs no sum of w, but loses up to four times
         eigh's accuracy on a rank-one matrix plus a small diagonal, and
         exact sums don't mend that: α has to agree with the rounded w.
         W(c, p) is every group's, taken here and stored by the panel's
         last launch, as nothing else reads it before then. */
      const int p = i - 1, cp = c - 1;
      T s = elt<T>((R)0);
      #pragma unroll 1
      for (int q = c + t; q < n; q += nthr()) s += ws.wv[q];
      const T al = elt<T>((R)-0.5) * ws.tau[cp] * bsum(s, sw);
      if (r >= c + (i < nbk) && r < n) M(w, r, p) += al * M(a, r, cp);
      if (t < i && i < nbk) {
        wc[t] = t == p ? M(w, c, p) + al * M(a, c, cp) : M(w, c, t);
        vc[t] = M(a, c, j0 + t);
      }
    }
    if (i == nbk) continue;
    barrier();
    /* A(c:n, c) −= A(c:n, j0:c) conj(W(c, 0:i))ᵀ
                    + W(c:n, 0:i) conj(A(c, j0:c))ᵀ */
    T x = elt<T>((R)0);
    if (r >= c && r < n) {
      T y = M(a, r, c);
      #pragma unroll 4
      for (int q = 0; q < i; q++) {
        const T wq = r == c ? wc[q] : M(w, r, q);
        y -= M(a, r, j0 + q) * conj(wc[q]) + wq * conj(vc[q]);
      }
      if (r == c) y = elt<T>(re(y));
      if (r == c + 1) ws.parts[0] = y, y = elt<T>((R)1);
      M(a, r, c) = y;
      if (r > c + 1) x = y;
    }
    if (c == n - 1) {
      if (t == 0) ws.tau[c] = elt<T>((R)0);
      continue;
    }
    /* The block's sums of x over 2^e_k, e_k the exponent of its largest
       part, −∞ for none: squares and products then have the columns'
       own magnitude. */
    R big = bmax(fmax(fabs(re(x)), fabs(im(x))), sh);
    const R ek = big == 0 ? -(R)INFINITY : big - big == 0 ? (R)ilogb(big) : 0;
    xs[t] = ek > -(R)INFINITY ? scaled(x, -(int)ek) : x;
    barrier();
    T *pk = ws.part(k);
    #pragma unroll 1
    for (int v = warp; v <= 2 * i; v += nw) {
      const T *y = v == 0  ? nullptr
                   : v <= i ? &M(w, 0, v - 1)
                            : &M(a, 0, j0 + v - 1 - i);
      T acc = elt<T>((R)0);
      #pragma unroll
      for (int j = lane; j < TR; j += 32) {
        const int q = k * TR + j;
        if (q < c + 2 || q >= n) continue;
        acc += y ? conj(y[q]) * xs[j] : elt<T>(abs2(xs[j]));
      }
      acc = warp_sum(acc);
      if (lane == 0) pk[v == 0 ? 0 : v <= i ? v + 1 : v + 1 + NB - i] = acc;
    }
    if (t == 0) pk[1] = elt<T>(ek);
    /* The last of the column's blocks makes its reflector, v, and
       t₁ = Wᴴv, t₂ = Vᴴv over the panel's earlier columns (v's first
       element 1), a lone block without the ticket. */
    if (per > 1 && !last_of(ws.ticket, per)) continue;
    barrier();
    if (t == 0) *ws.h = td_reflector(ws, n, c);
    barrier();
    const td_refl<T> h = *ws.h;
    int e;
    if (t < i)
      ws.tt[t] = conj(M(w, c + 1, t)) + h.of(td_sum(ws, n, c, 2 + t, 1, e));
    else if (t < 2 * i)
      ws.tt[NB + t - i] = conj(M(a, c + 1, j0 + t - i)) +
                          h.of(td_sum(ws, n, c, 2 + NB + t - i, 1, e));
    #pragma unroll 1
    for (int q = c + 2 + t; q < n; q += nthr()) M(a, q, c) = h.v(M(a, q, c));
  }
}

/* W's column i of panel [j0], c = j0 + i, but for −½ τ (wᴴv) v (td_col):
   w = τ (A v − V t₁ − W t₂), v = A(c+1:n, c), and wᴴv's terms. A warp a
   row r, reading column r of the trailing matrix, whole: conj(A(q, r))
   = A(r, q). */
template <class T>
D void td_hemv(void *wsp, int64_t nb, int n, int j0, int i) {
  typedef typename real_of<T>::R R;
  const int c = j0 + i, lane = tid() % 32, wpb = nthr() / 32;
  const int per = (n - c - 1 + wpb - 1) / wpb;
  const bool small = is_small(nb * per);
  #pragma unroll 1
  for (int64_t g = bid_x(); g < nb * per; g += ngx()) {
    int64_t b = g;
    const int r = c + 1 + (int)split(b, per, small) * wpb + tid() / 32;
    if (r >= n) continue;
    td_ws<T> ws(wsp, b, n);
    const T *a = ws.a, *col = &M(a, 0, r), *v = &M(a, 0, c);
    T y = elt<T>((R)0);
    #pragma unroll 4
    for (int q = c + 1 + lane; q < n; q += 32) y += conj(col[q]) * v[q];
    #pragma unroll 1
    for (int q = lane; q < i; q += 32)
      y -= M(a, r, j0 + q) * ws.tt[q] + M(ws.w, r, q) * ws.tt[NB + q];
    y = ws.tau[c] * warp_sum(y);
    if (lane == 0) M(ws.w, r, i) = y, ws.wv[r] = conj(y) * v[r];
  }
}

/* d from A's diagonal, once every update is in. */
template <class R> NOINLINE void td_diag(void *wsp, int64_t nb, int n, int P) {
  const bool small = is_small(nb * n);
  #pragma unroll 1
  for (int64_t g = (int64_t)bid_x() * nthr() + tid();
       g < nb * (int64_t)n; g += (int64_t)ngx() * nthr()) {
    int64_t b = g;
    const int c = (int)split(b, n, small);
    td_ws<R> ws(wsp, b, n, P * sizeof(R));
    ws.d[c] = ws.a[(c + (size_t)c * n) * P];
  }
}

/* Vc (row-major (n − j0 − 1) × nbk) the panel's reflectors, zeros above
   their units; then G = Vcᴴ Vc runs as a product, then larft (sp_block.h). */
template <class R>
NOINLINE void td_vcopy(void *wsp, int64_t nb, int n, int j0, int nbk, int P) {
  const int m = n - j0 - 1;
  const int64_t per = (int64_t)m * nbk;
  const bool small = is_small(nb * per);
  #pragma unroll 1
  for (int64_t g = (int64_t)bid_x() * nthr() + tid();
       g < nb * per; g += (int64_t)ngx() * nthr()) {
    int64_t b = g;
    const int k = (int)split(b, per, small);
    int64_t row = k;
    const int p = (int)split(row, nbk, small), r = j0 + 1 + (int)row;
    td_ws<R> ws(wsp, b, n, P * sizeof(R));
    int c = j0 + p;
    for (int q = 0; q < P; q++)
      ws.vc[(size_t)k * P + q] = r < c + 1 ? (R)0 : ws.a[(r + (size_t)c * n) * P + q];
  }
}

/* Z (column-major, T) from the eigenvectors of T (real); then, after the
   back-transformation, eigh's results. */
template <class R>
NOINLINE void td_zinit(const R *q, size_t qs, R *z, int64_t nb, int n, int P) {
  const size_t nn = (size_t)n * n;
  const bool small = is_small(nb * (int64_t)nn);
  #pragma unroll 1
  for (int64_t g = (int64_t)bid_x() * nthr() + tid();
       g < nb * (int64_t)nn; g += (int64_t)ngx() * nthr()) {
    int64_t b = g;
    const int64_t k = split(b, (int64_t)nn, small);
    z[g * P] = q[b * qs + k];
    if (P == 2) z[g * P + 1] = 0;
  }
}

/* w = d scaled back, v = Z row-major; NaN for a flagged matrix. */
template <class R>
NOINLINE void td_out(void *wsp, const R *d, size_t ds, const int *dcx, size_t es,
                                    const R *z, R *w, R *v, int64_t nb, int n, int P) {
  const size_t nn = (size_t)n * n;
  const bool small = is_small(nb * (int64_t)nn);
  #pragma unroll 1
  for (int64_t g = (int64_t)bid_x() * nthr() + tid();
       g < nb * (int64_t)nn; g += (int64_t)ngx() * nthr()) {
    int64_t b = g;
    const size_t k = (size_t)split(b, (int64_t)nn, small);
    td_ws<R> ws(wsp, b, n, P * sizeof(R));
    /* [dcx] is the solver's failure flag then its exponent. */
    bool ok = ws.ok[0] && !(dcx && dcx[b * es]);
    int ex = ws.ex[0] + (dcx ? dcx[b * es + 1] : 0);
    if (k < (size_t)n)
      w[b * n + k] = ok ? ldexp(d[b * ds + k], -ex) + (R)0 : (R)NAN;
    if (!v) continue;
    int64_t row = (int64_t)k;
    const int j = (int)split(row, n, small), i = (int)row;
    for (int q = 0; q < P; q++)
      v[g * P + q] = ok ? z[(b * nn + i + (size_t)j * n) * P + q] : (R)NAN;
  }
}

