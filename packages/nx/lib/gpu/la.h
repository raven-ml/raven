/*---------------------------------------------------------------------------
   Copyright (c) 2026 The Raven authors. All rights reserved.
   SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*/

/* The factorisations' steps: cholesky, lu, qr and solve_triangular,
   batched, at float32, float64, complex64 and complex128. nx.cuda and
   nx.amd compile this file alike, inside a namespace of their own, after
   their names.h and nx_kinds.h; each library's factor file reads a step's
   parameters, a struct whose fields bear the names used here, and gives
   the step its place: its matrix, its threads and its memory.

   Every routine computes in place in a C-contiguous matrix per batch
   element (a destination, or workspace, into which the plan copies the
   operand), by launches of the steps below and of the contraction's
   products. Each element of Cholesky, LU and the triangular solves gets
   the arithmetic of the textbook unblocked algorithm, right-looking,
   whatever the blocking: its updates, one mac each, in increasing step
   order (decreasing for an upper solve), starting from its own value,
   then its division. The blocks only choose which launch performs which
   updates: a product starts each element's chain from the element itself
   and takes its k products in order. QR's sums over rows follow their
   own order (below).

   A matrix's G threads are 16 or 32 lanes of one warp, several matrices a
   group, or the whole group. G <= 32 meet at the warp's fence, [mask]
   naming the lanes that take part; the whole group at a barrier. */

#ifndef NX_GPU_LA_H
#define NX_GPU_LA_H

/* Scalars

   T is float, double, c64 or c128 (nx_kinds.h's complex types), R its
   part's type. Every update of the routines is mac or nmac: one fused
   multiply-add on reals; on complex numbers two a part, the real part
   taking ar br then ai (-bi), the imaginary part ar bi then ai br, the
   order nx_kernel.mli numbers a complex contraction's terms in. */

typedef nx_c64 c64;
typedef nx_c128 c128;

template <typename T> struct Part { typedef T type; };
template <> struct Part<c64> { typedef float type; };
template <> struct Part<c128> { typedef double type; };
template <typename T> using R_of = typename Part<T>::type;

template <typename T> constexpr bool cplx = false;
template <> constexpr bool cplx<c64> = true;
template <> constexpr bool cplx<c128> = true;

D float re(float x) { return x; }
D double re(double x) { return x; }
D float re(c64 x) { return x.re; }
D double re(c128 x) { return x.re; }
D float im(float) { return 0; }
D double im(double) { return 0; }
D float im(c64 x) { return x.im; }
D double im(c128 x) { return x.im; }

template <typename T> D T mk(R_of<T> r, R_of<T> i) {
  if constexpr (cplx<T>) {
    T z;
    z.re = r;
    z.im = i;
    return z;
  } else {
    (void)i;
    return r;
  }
}

template <typename T> D T zero() { return mk<T>(0, 0); }
template <typename T> D T one() { return mk<T>(1, 0); }
template <typename T> D T nan_() { return mk<T>(NAN, NAN); }
template <typename T> D T neg(T x) { return mk<T>(-re(x), -im(x)); }
template <typename T> D T conj_(T x) { return mk<T>(re(x), -im(x)); }
template <typename T> D T conj_if(T x, bool c) { return c ? conj_(x) : x; }
template <typename T> D bool is_zero(T x) { return re(x) == 0 && im(x) == 0; }

/* c + a·b. */
template <typename T> D T mac(T c, T a, T b) {
  if constexpr (cplx<T>) {
    R_of<T> r = fma_(a.re, b.re, c.re);
    r = fma_(-a.im, b.im, r);
    R_of<T> i = fma_(a.re, b.im, c.im);
    i = fma_(a.im, b.re, i);
    return mk<T>(r, i);
  } else {
    return fma_(a, b, c);
  }
}

/* c − a·b, as c + (−a)·b. */
template <typename T> D T nmac(T c, T a, T b) { return mac(c, neg(a), b); }
template <typename T> D T mul(T a, T b) { return mac(zero<T>(), a, b); }

/* LU's magnitude: |re| + |im|. */
template <typename T> D R_of<T> mag(T x) {
  if constexpr (cplx<T>) return abs_(re(x)) + abs_(im(x));
  else return abs_(x);
}

/* x / d: on complex numbers each part divided by d's real part where d's
   imaginary part is zero, as Cholesky's diagonal is, else Smith's
   quotient (nx_kinds.h's Fdiv). */
D float divd(float x, float d) { return x / d; }
D double divd(double x, double d) { return x / d; }
D c64 divd(c64 x, c64 d) {
  if (d.im == 0) return mk<c64>(x.re / d.re, x.im / d.re);
  return nx_fdiv_c64(x, d);
}
D c128 divd(c128 x, c128 d) {
  if (d.im == 0) return mk<c128>(x.re / d.re, x.im / d.re);
  return nx_fdiv_c128(x, d);
}

D int64_t cdiv(int64_t a, int64_t b) { return (a + b - 1) / b; }

/* x of lane l + o of a segment of [w] lanes, else this lane's. */
template <typename T> D T t_down(T x, int o, int w, unsigned mask) {
  return mk<T>(seg_down(re(x), o, w, mask), seg_down(im(x), o, w, mask));
}

/* Triangular solve leaf */

/* x ← op(l)⁻¹ x for the lower triangular n × n view op(l), n at most the
   library's leaf, and the n × r view x of each matrix, a thread a column:
   x_i takes −l_ip x_p for p < i in increasing p, one nmac each, then is
   divided by l_ii unless [unit]. op(l)'s element (i, p) is l's at
   i·lrs + p·lcs, conjugated under [conj]: an upper triangle or an adjoint
   is a view of reversed or swapped strides, so its solve runs in its own
   order. Column [col] of matrix [z], thread [t] of the group, its
   values in [xs] NX_LA_TRSM_THREADS apart. */
template <typename T, class W>
D void trsm_col(const W &p, int64_t z, int64_t col, T *xs, int t) {
  const T *l = (const T *)p.l + z * p.sl;
  T *x = (T *)p.x + z * p.sx + col * p.xcs;
  const T *b = p.src ? (const T *)p.src + z * p.sx + col * p.xcs : x;
  const int n = (int)p.n;
  for (int i = 0; i < n; i++) xs[i * NX_LA_TRSM_THREADS + t] = b[i * p.xrs];
  bool zero_diag = false;
  for (int i = 0; i < n; i++) {
    T v = xs[i * NX_LA_TRSM_THREADS + t];
    const T *li = l + i * p.lrs;
    for (int q = 0; q < i; q++)
      v = nmac(v, conj_if(li[q * p.lcs], p.conj), xs[q * NX_LA_TRSM_THREADS + t]);
    if (!p.unit) {
      const T d = conj_if(li[i * p.lcs], p.conj);
      zero_diag |= is_zero(d);
      v = divd(v, d);
    }
    xs[i * NX_LA_TRSM_THREADS + t] = v;
  }
  for (int i = 0; i < n; i++)
    x[i * p.xrs] = p.whole && zero_diag ? nan_<T>() : xs[i * NX_LA_TRSM_THREADS + t];
}

/* LU panel */

/* A pivot candidate: [forced] where it is the row at the step's own
   position and its magnitude is NaN, which the search never leaves; else
   its magnitude, -1 for NaN, which nothing exceeds and which exceeds no
   number; then its position, the lesser winning a tie. [row] is its row
   in the group's tile, [src] its group. The order is total, so any tree
   of comparisons picks the same row: the sequential search's. */
template <typename R> struct Cand {
  R key;
  int64_t pos;
  int32_t forced, src;
  int64_t row;
};

static_assert(sizeof(Cand<float>) <= NX_LA_SLOT_HEAD && sizeof(Cand<double>) <= NX_LA_SLOT_HEAD,
              "a candidate fits a slot's head and the host's candidates' bytes");

template <typename R> D bool better(const Cand<R> &a, const Cand<R> &b) {
  if (a.forced != b.forced) return b.forced > a.forced;
  if (a.key != b.key) return b.key > a.key;
  return b.pos < a.pos;
}

template <typename R> D Cand<R> none() {
  Cand<R> c;
  c.key = -2;
  c.pos = INT64_MAX;
  c.forced = 0;
  c.src = -1;
  c.row = -1;
  return c;
}

template <typename R> D Cand<R> cand_xor(const Cand<R> &c, int o, int w, unsigned mask) {
  Cand<R> d;
  d.key = seg_xor(c.key, o, w, mask);
  d.pos = seg_xor(c.pos, o, w, mask);
  d.forced = seg_xor(c.forced, o, w, mask);
  d.src = seg_xor(c.src, o, w, mask);
  d.row = seg_xor(c.row, o, w, mask);
  return d;
}

/* The best candidate of a matrix's G threads: G of 16 or 32 lanes, or the
   whole group of [threads], through [s], a slot a warp, of the parity a
   step alternates so that its writes never meet the last step's reads. */
template <typename R>
D Cand<R> group_best(Cand<R> c, int G, unsigned mask, Cand<R> *s, unsigned threads) {
  const int width = G < 32 ? G : 32;
  for (int o = width / 2; o >= 1; o /= 2) {
    Cand<R> d = cand_xor(c, o, width, mask);
    if (better(c, d)) c = d;
  }
  if (G <= 32) return c;
  const int warps = (int)(threads / 32), wv = (int)(tid() / 32);
  if ((int)warp_lane() == 0) s[wv] = c;
  barrier();
  c = s[0];
  for (int q = 1; q < warps; q++)
    if (better(c, s[q])) c = s[q];
  return c;
}

/* LU of the panel of columns [c0, c0 + w) of rows [c0, m) of each matrix,
   in place: partial pivoting as nx_kernel.mli states it, then each later
   row's element divided by the pivot (not where the pivot is zero), then
   the panel's later columns updated by one nmac each. Rows stay where
   they were loaded; [pos] holds each row's position, and the interchange
   of step j swaps two positions. At the end each row is stored at its
   position, pivots[c0 + j] = c0 + p_j, and src_of[q] = the row now at
   position q (rows from c0), for gather.

   With P = 1, one launch: G threads a matrix, several matrices a group, or
   the group. With P > 1, P groups a matrix, group q holding the panel's
   rows [q·per, (q + 1)·per) in its tile, over steps + 1
   launches, launch k taking step k − 1's winner and update and step k's
   candidates: each group writes its best candidate and that row's values
   to its slot, and the next launch's groups find the same winner among
   the slots, the order being total. No group waits on another.

   The library places the unit: its matrix z and rows' group q, G and the
   thread's lane among them (Lu's fields), then for lu_run [mask], the
   group's [threads], the candidates' store [scr] and the [scr_parity]
   bytes from one step parity's half to the other's, the pivot row [us]
   with P > 1, and the tile and its positions. An offset, not an array of
   the halves, keeps [scr] in its address space where the step's parity
   picks the half. With P > 1 a matrix's slots are 2 P slot_bytes, step
   parity j's from byte j P slot_bytes, group q's slot_bytes further,
   computed from the words where used: on sm_89 the same offsets passed
   precomputed made one LU of order 4096 4.5% slower. */
template <typename T, class W> struct Lu {
  typedef R_of<T> R;
  const W &p;
  int64_t z, q, r0, rows, w, ldt, steps;
  int G, lane;

  /* The unit's rows and steps. */
  D void init() {
    const int64_t mp = p.m - p.c0;
    w = p.w;
    ldt = p.ld;
    r0 = q * p.per;
    rows = max((int64_t)0, min((int64_t)p.per, mp - r0));
    steps = min(mp, w);
  }

  /* The tile's rows from a, or from [src], and their positions. */
  D void load(T *tile, int64_t *pos, const T *a) {
    for (int64_t r = lane; r < rows; r += G)
      for (int64_t c = 0; c < w; c++)
        tile[r * ldt + c] = p.src ? ((const T *)p.src)[z * p.sbat + (r0 + r) * p.lda + c]
                                  : a[(r0 + r) * p.lda + c];
    for (int64_t r = lane; r < rows; r += G) pos[r] = r0 + r;
  }

  /* A row's candidate for step j. */
  D Cand<R> cand(const T *tile, int64_t r, int64_t ps, int64_t j) {
    R mg = mag(tile[r * ldt + j]);
    Cand<R> c;
    c.key = mg != mg ? (R)-1 : mg;
    c.pos = ps;
    c.forced = ps == j && mg != mg;
    c.src = (int32_t)q;
    c.row = r;
    return c;
  }

  /* Step j with pivot row u at position pj: the interchange, each later
     row's multiplier and update; the best candidate for step j + 1. */
  D Cand<R> step(T *tile, int64_t *pos, const T *u, int64_t j, int64_t pj) {
    if (q == 0 && lane == 0) p.piv[z * p.spiv + p.c0 + j] = p.c0 + pj;
    const T d = u[j];
    const bool divide = !is_zero(d);
    Cand<R> next = none<R>();
    for (int64_t r = lane; r < rows; r += G) {
      int64_t ps = pos[r];
      if (ps == j) ps = pj;
      else if (ps == pj) ps = j;
      pos[r] = ps;
      if (ps <= j) continue;
      T *tr = tile + r * ldt;
      T l = tr[j];
      if (divide) l = divd(l, d);
      tr[j] = l;
      for (int64_t c = j + 1; c < w; c++) tr[c] = nmac(tr[c], l, u[c]);
      if (j + 1 < steps) {
        Cand<R> cd = cand(tile, r, ps, j + 1);
        if (better(next, cd)) next = cd;
      }
    }
    return next;
  }

  /* Every row at its position; perm, or src_of. */
  D void store(const T *tile, const int64_t *pos, T *a) {
    for (int64_t r = lane; r < rows; r += G)
      for (int64_t c = 0; c < w; c++) a[pos[r] * p.lda + c] = tile[r * ldt + c];
    int64_t *src_of = p.src_of + z * (p.m - p.c0);
    for (int64_t r = lane; r < rows; r += G) {
      if (p.perm) p.perm[z * p.sperm + pos[r]] = r0 + r;
      else src_of[pos[r]] = r0 + r;
    }
  }
};

/* The unit's launch. One launch runs every step; launch k of several,
   step k − 1 from the slots, then step k's candidates. Each of load, step
   and store is called from one place, so that inlining them costs one
   copy. */
template <typename T, class W>
D void lu_run(Lu<T, W> &s, bool many, unsigned mask, unsigned threads, uint8_t *scr, int64_t scr_parity, T *us,
              T *tile, int64_t *pos) {
  typedef R_of<T> R;
  const W &p = s.p;
  T *a = (T *)p.a + s.z * p.sbat + p.c0 * p.lda + p.c0;
  const int64_t k = p.k;
  uint8_t *slots = many ? (uint8_t *)p.slots + s.z * 2 * p.P * p.slot_bytes : nullptr;
  /* Step j's slot of group i. */
  auto slot = [&](int64_t j, int64_t i) { return slots + ((j & 1) * p.P + i) * p.slot_bytes; };
  /* Step j's candidates' store. */
  auto cands = [&](int64_t j) { return (Cand<R> *)(scr + (j & 1) * scr_parity); };
  Cand<R> best = none<R>();
  if (!many || k == 0) {
    s.load(tile, pos, (const T *)a);
    if (!many) meet(s.G, mask);
    for (int64_t r = s.lane; r < s.rows; r += s.G) {
      Cand<R> c = s.cand(tile, r, pos[r], 0);
      if (better(best, c)) best = c;
    }
  }
  const int64_t from = many ? max(k - 1, (int64_t)0) : 0, to = many ? k : s.steps;
  for (int64_t j = from; j < to; j++) {
    const T *u;
    int64_t pj;
    if (many) {
      Cand<R> c = none<R>();
      for (int64_t i = tid(); i < p.P; i += threads) {
        const Cand<R> d = *(const Cand<R> *)slot(j, i);
        if (better(c, d)) c = d;
      }
      c = group_best(c, s.G, mask, cands(0), threads);
      const T *src = (const T *)(slot(j, c.src) + NX_LA_SLOT_HEAD);
      for (int64_t c2 = j + tid(); c2 < s.w; c2 += threads) us[c2] = src[c2];
      barrier();
      u = us;
      pj = c.pos;
    } else {
      best = group_best(best, s.G, mask, cands(j), threads);
      u = tile + best.row * s.ldt;
      pj = best.pos;
    }
    best = s.step(tile, pos, u, j, pj);
    if (!many) meet(s.G, mask);
  }
  if (many && k < s.steps) {
    best = group_best(best, s.G, mask, cands(1), threads);
    uint8_t *mine = slot(k, s.q);
    if (tid() == 0) *(Cand<R> *)mine = best;
    T *vals = (T *)(mine + NX_LA_SLOT_HEAD);
    if (best.src == s.q)
      for (int64_t c = k + tid(); c < s.w; c += threads) vals[c] = tile[best.row * s.ldt + c];
    return;
  }
  s.store(tile, pos, a);
}

/* Cholesky */

/* L of the diagonal block of order nb at (k, k) of matrix [z], in place,
   right-looking: L_jj = sqrt (re a_jj), the column below divided by it,
   then each later element (i, c), c <= i, takes −conj(L_cj) L_ij, one
   nmac. Reads the block's lower triangle and the real parts of its
   diagonal alone. [fail] is set for a matrix that meets a pivot that is
   not positive, or NaN; with [src], the whole matrix is read from it and
   stored whole, Lower or [upper], NaN where it fails. G threads, [lane]
   this one, a matrix, in [tile]. */
template <typename T, class W> D void chol_matrix(const W &p, int64_t z, T *tile, int G, int lane, unsigned mask) {
  typedef R_of<T> R;
  const int nb = (int)p.nb, ldt = (int)p.ld;
  const int64_t lda = p.lda, cs = p.cs;
  T *a = (T *)p.a + z * p.sbat + p.k * (lda + cs);
  const T *src = p.src ? (const T *)p.src + z * p.sbat : a;
  for (int r = 0; r < nb; r++)
    for (int c = lane; c <= r; c += G) tile[r * ldt + c] = src[r * lda + c * cs];
  meet(G, mask);
  bool failed = false;
  for (int j = 0; j < nb; j++) {
    R d = re(tile[j * ldt + j]);
    failed |= !(d > 0);
    R s = sqrt_(d);
    for (int i = j + 1 + lane; i < nb; i += G) tile[i * ldt + j] = divd(tile[i * ldt + j], mk<T>(s, 0));
    meet(G, mask);
    if (lane == 0) tile[j * ldt + j] = mk<T>(s, 0);
    for (int i = j + 1 + lane; i < nb; i += G) {
      T l = tile[i * ldt + j];
      for (int c = j + 1; c <= i; c++)
        tile[i * ldt + c] = nmac(tile[i * ldt + c], conj_(tile[c * ldt + j]), l);
    }
    meet(G, mask);
  }
  if (p.src) {
    for (int r = 0; r < nb; r++)
      for (int c = lane; c < nb; c += G) {
        T x = c == r ? tile[r * ldt + r]
              : p.upper ? (c > r ? conj_(tile[c * ldt + r]) : zero<T>())
                        : (c < r ? tile[r * ldt + c] : zero<T>());
        a[r * lda + c * cs] = failed ? nan_<T>() : x;
      }
    return;
  }
  if (failed && lane == 0) p.fail[z] = 1;
  for (int r = 0; r < nb; r++)
    for (int c = lane; c <= r; c += G) a[r * lda + c * cs] = tile[r * ldt + c];
}

/* Element e = (i, j) of matrix [a], one of n × n: NaN where its matrix
   [failed]; else under [upper] U = Lᴴ, each element below the diagonal
   moved conjugated above it, else the elements above the diagonal +0. The
   diagonal stays. Under [tr], the matrix holds Lᵀ, which it leaves as L
   or U. */
template <typename T>
D void chol_finish_at(T *a, bool failed, int64_t e, int64_t i, int64_t j, int64_t n, bool upper, bool tr) {
  if (failed) {
    a[e] = nan_<T>();
    return;
  }
  if (tr) {
    /* Element (i, j) above the diagonal holds L_ji: U_ij = conj(L_ji) in
       place, or L_ji moved below. */
    if (i > j && upper) a[e] = zero<T>();
    if (i >= j) return;
    if (upper) {
      a[e] = conj_(a[e]);
    } else {
      a[j * n + i] = a[e];
      a[e] = zero<T>();
    }
    return;
  }
  if (i <= j) {
    if (i < j && !upper) a[e] = zero<T>();
    return;
  }
  if (!upper) return;
  a[j * n + i] = conj_(a[e]);
  a[e] = zero<T>();
}

/* Elementwise steps, an element each, the library having split its
   launch's index. An element is P parts of R, 2 where complex. */

/* Triangular solves' diagonal: flag[z] = 1 where element i of matrix z's
   diagonal, at z sa + i sd, is zero. */
template <typename R>
D void diag_zero_at(const R *a, int32_t *flag, int64_t z, int64_t i, int64_t sa, int64_t sd, int P) {
  const R *d = a + (z * sa + i * sd) * P;
  if (d[0] == 0 && (P == 1 || d[1] == 0)) flag[z] = 1;
}

/* Element i of matrix z of x, at z sx + i, NaN where flag[z]. */
template <typename R> D void nan_at(R *x, const int32_t *flag, int64_t z, int64_t i, int64_t sx, int P) {
  if (!flag[z]) return;
  R *y = x + (z * sx + i) * P;
  for (int q = 0; q < P; q++) y[q] = NAN;
}

/* Element e = (row, col) of matrix z of q, of nq: the first qc columns of
   the m × m identity. */
template <typename R> D void qr_q_at(R *q, int64_t z, int64_t e, int64_t row, int64_t col, int64_t nq, int P) {
  R *x = q + (z * nq + e) * P;
  x[0] = row == col ? 1 : 0;
  if (P == 2) x[1] = 0;
}

/* Element e = (i, c) of matrix z of r, of nr: the upper triangle of f's
   first rows, m × n, zero below it, past row m and without f. */
template <typename R>
D void qr_r_at(R *r, const R *f, int64_t z, int64_t e, int64_t i, int64_t c, int64_t m, int64_t n, int64_t nr,
               int P) {
  R *x = r + (z * nr + e) * P;
  const bool kept = c >= i && i < m && f;
  for (int q = 0; q < P; q++) x[q] = kept ? f[(z * m * n + i * n + c) * P + q] : 0;
}

/* Element e = (r, c) of matrix z of the dense V of a panel, of nv: f's
   columns [c0, c0 + w) of rows [c0, m), f being m × n, below the diagonal,
   1 on it and +0 above it. */
template <typename R>
D void dense_v_at(R *v, const R *f, int64_t z, int64_t e, int64_t r, int64_t c, int64_t m, int64_t n, int64_t c0,
                  int64_t nv, int P) {
  const R *x = f + (z * m * n + (c0 + r) * n + c0 + c) * P;
  R *y = v + (z * nv + e) * P;
  y[0] = r > c ? x[0] : r == c ? 1 : 0;
  if (P == 2) y[1] = r > c ? x[1] : 0;
}

/* QR */

/* Sums over rows run in this order: the rows of the matrix in blocks of
   NX_LA_QBLK from row 0, each block in 16 lanes by row mod 16, each lane
   from +0 in increasing row, lane l taking lane l + 8, then l + 4, l + 2,
   l + 1; then the blocks from the panel's first, 32 to a superblock
   combined by the same tree over 32 (l + 16 first), superblocks added in
   increasing order from the first. A row outside the sum adds nothing to
   its lane. */
#define QSUP 32

template <typename T, bool MAX> D T combine(T x, T y) {
  if (MAX) return mk<T>(max_(re(x), re(y)), 0);
  return mk<T>(re(x) + re(y), im(x) + im(y));
}

/* A value's partials of [nb] blocks combined by one warp, [part(b)] block
   b's: superblocks of QSUP by the tree, then in order. Every lane returns
   it. */
template <typename T, bool MAX, typename F> D T blocks_tree(int64_t nb, F part) {
  const int ln = (int)warp_lane();
  T total = zero<T>();
  for (int64_t s0 = 0; s0 < nb; s0 += QSUP) {
    const int64_t here = min((int64_t)QSUP, nb - s0);
    T x = zero<T>();
    if (ln < here) x = part(s0 + ln);
    for (int o = 16; o >= 1; o /= 2) {
      T y = t_down(x, o, 32, 0xffffffffu);
      if (ln + o < here) x = combine<T, MAX>(x, y);
    }
    x = mk<T>(lane_of(re(x), 0), lane_of(im(x), 0));
    total = s0 == 0 ? x : combine<T, MAX>(total, x);
  }
  return total;
}

/* LAPACK's least normal over the unit roundoff. */
template <typename R> D R safmin() {
  return sizeof(R) == 4 ? (R)0x1p-102 : (R)0x1p-969;
}

/* sqrt (a² + b² + c²), scaled (xLAPY3). */
template <typename R> D R lapy3(R a, R b, R c) {
  R xa = abs_(a), xb = abs_(b), xc = abs_(c);
  R w = max_(xa, max_(xb, xc));
  if (w == 0 || w != w) return xa + xb + xc;
  xa /= w;
  xb /= w;
  xc /= w;
  return w * sqrt_(fma_(xa, xa, fma_(xb, xb, xc * xc)));
}

/* What a reduction sums a row: step j's [MAIN] values, |x|² then
   conj(x) a_c for each later column, or [GRAM] pairs of V's columns from
   pair v0. */
enum { MAIN, GRAM };

/* Householder QR of the panel of columns [c0, c0 + w) of rows [c0, m) of
   each matrix f, in place: LAPACK's xGEQR2 with xLARFG's reflectors, the
   panel's rows held by P groups as LU's are, in whole NX_LA_QBLK blocks
   of rows. Step j's sums over the rows below the diagonal, Σ|x_i|² and
   s_c = Σ conj(x_i) a_ic for the later columns, take one reduction, each
   block's over x at a power of two of its own (see [partials]); then
   v = [1; x σ], σ = 1 / (α − β), w_c = a_jc + conj(σ) s_c, and
   a_ic −= (conj(τ) w_c) v_i, one nmac each. Then the dense V (ones on its
   diagonal, zeros above), where asked, and T with
   H_0 ⋯ H_(w−1) = I − V T Vᴴ (xLARFT), from Vᴴ V by the same reductions.
   Where the panel is the whole matrix (P = 1), it stores the first qc
   columns of Q = I − V (T V1ᴴ) and the qc rows of R. With P > 1 each
   meeting of the groups is a launch boundary (see the stages below): the
   results are P = 1's.

   A panel's launches with P > 1, by [stage] (kernels.h): launch (STEP, k)
   finishes step k − 1 and takes step k's partials, (PAIRS, i) the Gram
   pairs' batch i − 1 into the pairs' store and batch i's partials, and
   after the last batch T.

   The library places the unit (matrix z, rows' group q, G threads, [lane]
   this one, [hmask] its half-warp's lanes) and its memory: the sums'
   values [vals], a step's w_c [tc], T [ts], the partials [parts], a
   sum's blocks, the second parity's [store] elements on, step j's row of
   R [drow], and the tile. */
template <typename T, class W> struct Qr {
  typedef R_of<T> R;
  const W &p;
  int64_t z, q, w, ldt, c0, m, most, lo, hi, rows, nblocks, b_first, store;
  int G, lane;
  unsigned hmask;
  T *vals, *parts, *tile, *drow, *tc, *ts;
  int parity;

  /* The unit's rows and its sums' blocks. */
  D void init() {
    w = p.w;
    ldt = p.ld;
    c0 = p.c0;
    m = p.m;
    most = p.most;
    b_first = c0 / NX_LA_QBLK;
    nblocks = (m - 1) / NX_LA_QBLK - b_first + 1;
    const int64_t bpc = p.per / NX_LA_QBLK;
    lo = max(c0, (b_first + q * bpc) * NX_LA_QBLK);
    hi = min(m, (b_first + (q + 1) * bpc) * NX_LA_QBLK);
    rows = max((int64_t)0, hi - lo);
  }

  D void sync() { meet(G, G == 16 ? hmask : 0xffffffffu); }

  /* V's element (i, c) from the tile's row. */
  D T vd(const T *row, int64_t i, int64_t c) {
    int64_t rr = i - c0;
    return rr > c ? row[c] : rr == c ? one<T>() : zero<T>();
  }

  D T term(int mode, int v, T acc, const T *row, int64_t i, int64_t j, R s, R t, int64_t v0) {
    if (mode == GRAM) {
      int64_t x = v0 + v, pa = 0;
      while ((pa + 1) * (2 * w - pa - 2) / 2 <= x) pa++;
      int64_t pb = x - pa * (2 * w - pa - 1) / 2 + pa + 1;
      return mac(acc, conj_(vd(row, i, pa)), vd(row, i, pb));
    }
    const T x = mk<T>(re(row[j]) * s * t, im(row[j]) * s * t);
    if (v == 0) return mk<T>(fma_(re(x), re(x), fma_(im(x), im(x), re(acc))), 0);
    return mac(acc, conj_(x), row[j + v]);
  }

  /* This group's partials of [nv] values over the rows from [from], one
     per NX_LA_QBLK block of rows, into the store of [parity]. MAIN sums
     x 2^-e, e the exponent of the largest part of x in the block of rows,
     stored last: squares and products then have the columns' own
     magnitude, as LAPACK's v_i a_ic do. The scale is exact, by two
     factors, as 2^-e may exceed the largest float. */
  NOINLINE void partials(int mode, int nv, int64_t from, int64_t j, int64_t v0) {
    const int H = G / 16, h = lane / 16, hl = lane % 16;
    const int64_t my_b0 = lo / NX_LA_QBLK, my_nb = rows > 0 ? (hi - 1) / NX_LA_QBLK - my_b0 + 1 : 0;
    T *pp = parts + parity * store + (my_b0 - b_first) * most;
    auto rows_of = [&](int64_t b, auto f) {
      for (int64_t i = (my_b0 + b) * NX_LA_QBLK + hl; i < (my_b0 + b + 1) * NX_LA_QBLK; i += 16)
        if (i >= from && i >= lo && i < hi) f(i, tile + (i - lo) * ldt);
    };
    for (int64_t b = h; b < my_nb && mode == MAIN; b += H) {
      T big = zero<T>();
      rows_of(b, [&](int64_t, const T *row) {
        big = combine<T, true>(big, mk<T>(max_(abs_(re(row[j])), abs_(im(row[j]))), 0));
      });
      for (int o = 8; o >= 1; o /= 2) big = combine<T, true>(big, t_down(big, o, 16, hmask));
      const R x = re(big);
      if (hl == 0) pp[(b + 1) * most - 1] = mk<T>(x == 0 ? -(R)INFINITY : x - x == 0 ? (R)ilogb_(x) : 0, 0);
    }
    if (mode == MAIN) sync();
    for (int64_t t = h; t < my_nb * nv; t += H) {
      const int64_t b = t / nv;
      const int v = (int)(t % nv);
      const R x = mode == MAIN ? re(pp[(b + 1) * most - 1]) : 0;
      const int e = x - x == 0 ? (int)x : 0;
      const R s0 = ldexp_((R)1, -e / 2), s1 = ldexp_((R)1, -e - -e / 2);
      T acc = zero<T>();
      rows_of(b, [&](int64_t i, const T *row) { acc = term(mode, v, acc, row, i, j, s0, s1, v0); });
      for (int o = 8; o >= 1; o /= 2) acc = combine<T, false>(acc, t_down(acc, o, 16, hmask));
      if (hl == 0) pp[b * most + v] = acc;
    }
  }

  /* Every block's partials of [parity]'s store combined into vals, MAIN's
     at the largest e of the blocks, which it returns: exactly, but where a
     sum passes below the least normal number. */
  NOINLINE int tree(int mode, int nv) {
    const T *pp = parts + parity * store;
    auto exponent = [&](int64_t b) { return mode == MAIN ? re(pp[(b + 1) * most - 1]) : 0; };
    R e = exponent(0);
    if (G < 32) { /* one block */
      for (int v = lane; v < nv; v += G) vals[v] = pp[v];
    } else {
      e = re(blocks_tree<T, true>(nblocks, [&](int64_t b) { return mk<T>(exponent(b), 0); }));
      for (int v = lane / 32; v < nv; v += G / 32) {
        const T x = blocks_tree<T, false>(nblocks, [&](int64_t b) {
          const R d = exponent(b) - e; /* not a number of rows without x */
          const T y = pp[b * most + v];
          const int k = d < 0 && d > -(R)INFINITY ? (int)d * (v == 0 ? 2 : 1) : 0;
          return k == 0 ? y : mk<T>(ldexp_(re(y), k), ldexp_(im(y), k));
        });
        if (lane % 32 == 0) vals[v] = x;
      }
    }
    sync();
    return e > -(R)INFINITY ? (int)e : 0;
  }

  /* A reduction within one launch (P = 1). */
  NOINLINE int reduce(int mode, int nv, int64_t from, int64_t j, int64_t v0) {
    partials(mode, nv, from, j, v0);
    sync();
    const int e = tree(mode, nv);
    parity ^= 1;
    return e;
  }

  /* This group's rows of the panel. */
  NOINLINE void load() {
    const T *a = (const T *)p.a + z * p.sbat;
    for (int64_t r = lane; r < rows; r += G)
      for (int64_t c = 0; c < w; c++) tile[r * ldt + c] = a[(lo + r) * p.lda + c0 + c];
    sync();
  }

  /* Step j's diagonal row, from its owner. */
  D void diagonal(int64_t j) {
    const int64_t jr = c0 + j;
    T *dr = drow + (j & 1) * w;
    if (jr >= lo && jr < hi)
      for (int64_t c = j + lane; c < w; c += G) dr[c] = tile[(jr - lo) * ldt + c];
  }

  /* Step j from its sums in vals, over x 2^-e: the reflector, xLARFG's
     scaling of x, α and β by 1 / safmin until β is normal (each exact,
     the sums' scale following), τ, and the update of this group's
     rows. */
  NOINLINE void finish(int64_t j, int e) {
    const int64_t jr = c0 + j;
    const T *dr = drow + (j & 1) * w;
    const R sf = safmin<R>();
    const T alpha = dr[j];
    R ar = re(alpha), ai = im(alpha), beta = 0;
    R xnorm = ldexp_(sqrt_(re(vals[0])), e);
    const bool reflect = !(xnorm == 0 && ai == 0);
    int knt = 0;
    if (reflect) {
      beta = -copysign_(lapy3(ar, ai, xnorm), ar);
      while (abs_(beta) < sf && knt < 20) {
        knt++;
        for (int64_t i = max(lo, jr + 1) + lane; i < hi; i += G) {
          T &x = tile[(i - lo) * ldt + j];
          x = mk<T>(re(x) * (1 / sf), im(x) * (1 / sf));
        }
        ar *= 1 / sf;
        ai *= 1 / sf;
        /* A zero x's sums are zero at any scale: e stays, σ's scaled
           copy finite. */
        if (re(vals[0]) != 0) e -= ilogb_(sf);
        xnorm = ldexp_(sqrt_(re(vals[0])), e);
        beta = -copysign_(lapy3(ar, ai, xnorm), ar);
      }
    }
    T tau = zero<T>(), sigma = zero<T>();
    if (reflect) {
      tau = mk<T>((beta - ar) / beta, -ai / beta);
      sigma = divd(one<T>(), mk<T>(ar - beta, ai));
      for (int c = 0; c < knt; c++) beta *= sf;
      /* w_c = a_jc + conj(σ) s_c, s_c = 2^e times the sums. */
      const T se = mk<T>(ldexp_(re(sigma), e), ldexp_(im(sigma), e));
      for (int64_t c = j + 1 + lane; c < w; c += G)
        tc[c] = mul(conj_(tau), mac(dr[c], conj_(se), vals[c - j]));
    }
    if (lane == 0 && q == 0) ((T *)p.tau)[z * p.stau + c0 + j] = tau;
    ts[j * w + j] = tau; /* T's diagonal, for T below */
    sync();
    for (int64_t i = max(lo, jr) + lane; i < hi && reflect; i += G) {
      T *row = tile + (i - lo) * ldt;
      if (i == jr) {
        row[j] = mk<T>(beta, 0);
        for (int64_t c = j + 1; c < w; c++) row[c] = mk<T>(re(row[c]) - re(tc[c]), im(row[c]) - im(tc[c]));
        continue;
      }
      const T v = mul(row[j], sigma);
      row[j] = v;
      for (int64_t c = j + 1; c < w; c++) row[c] = nmac(row[c], tc[c], v);
    }
    sync();
  }

  /* The factored panel and dense V from this group's rows. */
  NOINLINE void panel() {
    T *a = (T *)p.a + z * p.sbat;
    T *vo = p.v ? (T *)p.v + z * p.sv : nullptr;
    for (int64_t r = lane; r < rows && !p.q; r += G)
      for (int64_t c = 0; c < w; c++) {
        a[(lo + r) * p.lda + c0 + c] = tile[r * ldt + c];
        if (vo) vo[(lo + r - c0) * w + c] = vd(tile + r * ldt, lo + r, c);
      }
  }

  /* T: T_ii = τ_i, T[0:i, i] = −τ_i T[0:i, 0:i] g[0:i, i] from the pairs
     g, a column a turn, lane r its row r; one warp, or the 16 lanes. */
  NOINLINE void larft(const T *gram) {
    const int width = G < 32 ? G : 32;
    if (lane < width) {
      for (int64_t i = 0; i < w; i++) {
        const T ti = ts[i * w + i];
        for (int64_t r = lane; r < w; r += width) {
          if (r >= i) {
            if (r > i) ts[r * w + i] = zero<T>();
            continue;
          }
          T x = zero<T>();
          for (int64_t c = r; c < i; c++) x = mac(x, ts[r * w + c], gram[c * (2 * w - c - 1) / 2 + (i - c - 1)]);
          ts[r * w + i] = mul(neg(ti), x);
        }
        warp_meet(G == 16 ? hmask : 0xffffffffu);
      }
    }
    sync();
    if (p.t && q == 0) {
      T *to = (T *)p.t + z * p.st;
      for (int64_t r = 0; r < w; r++)
        for (int64_t c = lane; c < w; c += G) to[r * p.ldto + c] = ts[r * w + c];
    }
  }
};

/* The unit's launch, given the Gram pairs [gram], M where Q is stored,
   and with P > 1 the pairs' store [gstore]. */
template <typename T, class W> D void qr_run(Qr<T, W> &s, bool many, T *gram, T *M, T *gstore) {
  const W &p = s.p;
  const int64_t w = s.w, c0 = s.c0, m = s.m, most = s.most, z = s.z;
  const int G = s.G, lane = s.lane;
  const int64_t npair = w * (w - 1) / 2;
  T *vals = s.vals, *ts = s.ts, *tile = s.tile;
  s.parity = 0;
  const int64_t steps = min(m - c0, w);
  /* Gram pairs' batches, and step j's values. */
  const int64_t batches = cdiv(npair, most);
  auto nv = [&](int64_t j) { return (int)(w - j); };
  auto nvg = [&](int64_t i) { return (int)min(most, npair - i * most); };

  if (many) {
    const int64_t k = p.k;
    if (p.stage == NX_LA_QR_STEP) {
      if (k == 0) {
        s.load();
      } else {
        s.parity = (int)((k - 1) & 1);
        const int e = s.tree(MAIN, nv(k - 1));
        s.finish(k - 1, e);
      }
      if (k < steps) {
        s.diagonal(k);
        s.parity = (int)(k & 1);
        s.partials(MAIN, nv(k), c0 + k + 1, k, 0);
        return;
      }
      s.panel();
      if (!p.t) return;
      s.parity = (int)(steps & 1);
      s.partials(GRAM, nvg(0), c0, 0, 0);
      return;
    }
    /* NX_LA_QR_PAIRS, k = i: batch i − 1 into the store, batch i's sums;
       after the last, T. */
    if (s.q == 0) {
      s.parity = (int)((steps + k - 1) & 1);
      s.tree(GRAM, nvg(k - 1));
      for (int v = lane; v < nvg(k - 1); v += G) gstore[(k - 1) * most + v] = vals[v];
    }
    if (k < batches) {
      s.parity = (int)((steps + k) & 1);
      s.partials(GRAM, nvg(k), c0, 0, k * most);
      return;
    }
    if (s.q != 0) return;
    s.sync();
    for (int64_t v = lane; v < npair; v += G) gram[v] = gstore[v];
    for (int64_t i = lane; i < w; i += G) ts[i * w + i] = ((const T *)p.tau)[z * p.stau + c0 + i];
    s.sync();
    s.larft(gram);
    return;
  }

  s.load();
  for (int64_t j = 0; j < steps; j++) {
    s.diagonal(j);
    const int e = s.reduce(MAIN, nv(j), c0 + j + 1, j, 0);
    s.finish(j, e);
  }

  /* The factored panel; dense V; T from Vᴴ V. */
  s.panel();
  if (!p.t && !p.q) return;
  /* Pair v = (pa < pb), row-major: Σ_i conj(V_i,pa) V_i,pb. */
  for (int64_t i = 0; i < batches; i++) {
    s.reduce(GRAM, nvg(i), c0, 0, i * most);
    for (int v = lane; v < nvg(i); v += G) gram[i * most + v] = vals[v];
    s.sync();
  }
  s.larft(gram);
  if (!p.q) return;
  /* The whole matrix: M = T V1ᴴ (steps × qc), Q = I − V M, R. A panel
     wider than its rows has [steps] reflectors: T's later columns were
     never written, so no sum reads them. */
  const int64_t qc = p.qc;
  for (int64_t c = lane; c < qc; c += G)
    for (int64_t r = 0; r < steps; r++) {
      T x = zero<T>();
      for (int64_t s2 = r; s2 < steps; s2++) x = mac(x, ts[r * w + s2], conj_(s.vd(tile + c * s.ldt, c, s2)));
      M[r * qc + c] = x;
    }
  s.sync();
  T *qo = (T *)p.q + z * m * qc;
  for (int64_t i = 0; i < m; i++)
    for (int64_t c = lane; c < qc; c += G) {
      T x = i == c ? one<T>() : zero<T>();
      for (int64_t s2 = 0; s2 < steps && s2 <= i; s2++) x = nmac(x, s.vd(tile + i * s.ldt, i, s2), M[s2 * qc + c]);
      qo[i * qc + c] = x;
    }
  T *ro = (T *)p.r + z * qc * p.n;
  for (int64_t i = 0; i < qc; i++)
    for (int64_t c = lane; c < p.n; c += G) ro[i * p.n + c] = c >= i ? tile[i * s.ldt + c] : zero<T>();
}

#endif
