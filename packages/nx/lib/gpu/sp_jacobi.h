/*---------------------------------------------------------------------------
   Copyright (c) 2026 The Raven authors. All rights reserved.
   SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*/

/* eigh and svd of small matrices, each in its block's shared memory, by
   cyclic Jacobi in parallel order.

   A round rotates n/2 disjoint pairs of indices at once, the pairs of the
   round-robin tournament (Brent and Luk 1985), so that n − 1 rounds, n
   rounded up to even, rotate every pair once: a sweep. A pair is rotated
   where its coupling is not negligible against its diagonal, and sweeps
   repeat until one rotates nothing (svd: nothing beyond rounding's
   reach). A rotation J = [c, s·e; −s·ē, c], e the coupling's phase,
   makes the pair's 2 × 2 Hermitian problem diagonal (Golub and Van
   Loan, Alg. 8.5.1, made complex by the phase).

   eigh rotates both sides of a, a ← Jᴴ a J, and v ← v J. svd rotates the
   columns of the tall orientation g of a, g ← g J, v ← v J, the pair's
   problem being their Gram matrix (Hestenes's one-sided Jacobi); at the
   end g's columns are the singular values times u's columns.

   A block holds [per] matrices, NT / (their elements), at least one;
   the block's threads split into one group per matrix, and svd's group
   into an aligned group of lanes a pair. Every group runs the block's
   rounds, its barriers among them, until no matrix of the block
   rotates, but a matrix rotates only until its own sweeps stop: eigh's
   at the first sweep that rotates nothing, which changes nothing; svd's
   at the first whose rotations are all within rounding's reach, after
   which it is left as it is. So a matrix's bits are those it has alone,
   whatever its neighbours: [per] and a pair's lanes follow from its
   shape. Shared reductions combine in a fixed order or by integer
   maxima and ands, which no order changes. */

#include "sp_common.h"

#define NT NX_SP_THREADS
/* The elements of a round a thread holds: NT / per threads cover a
   matrix's at most 1024 elements, or per's at most NT. */
#define ROW 4

/* The pair [i] of round [r] among [np] indices, np even: index np − 1
   meets r, and the others meet by reflection about r. */
D void pair_of(int r, int i, int np, int *p, int *q) {
  int a, b;
  if (i == 0) {
    a = np - 1;
    b = r;
  } else {
    a = (r + i) % (np - 1);
    b = (r - i + np - 1) % (np - 1);
  }
  *p = a < b ? a : b;
  *q = a < b ? b : a;
}

/* The rotation of the Hermitian 2 × 2 [x y; ȳ z], y ≠ 0: column p of J
   is (c, −s·ē), column q (s·e, c), e = y / |y|, and the new diagonal is
   x − t|y|, z + t|y|. */
template <class T, class R>
D void rotation(R x, R z, T y, R g, R *c, T *bp, T *bq, R *t) {
  T e = cdiv(y, elt<T>(g));
  R tau = (z - x) / (2 * g);
  *t = (tau >= 0 ? (R)1 : (R)-1) / (fabs(tau) + hypot((R)1, tau));
  *c = 1 / hypot((R)1, *t);
  R s = *t * *c;
  *bp = elt<T>(-s) * conj(e);
  *bq = elt<T>(s) * e;
}

/* The larger magnitude of [x]'s parts. */
template <class T> D typename real_of<T>::R part(T x) {
  return fmax(fabs(re(x)), fabs(im(x)));
}

/* Shared state: per matrix of the block, its flags and its largest
   magnitude's bits; and the arrays each round reads. */
struct slots {
  int finite[NT], rotated[NT], failed[NT], done[NT];
  unsigned long long big[NT];
};

template <class R> D unsigned long long bits_of(R x) {
  return sizeof(R) == 4 ? (unsigned long long)f32_bits((float)x)
                        : (unsigned long long)f64_bits(x);
}
template <class R> D R of_bits(unsigned long long b) {
  return sizeof(R) == 4 ? (R)bits_f32((unsigned)b)
                        : (R)bits_f64((long long)b);
}

/* Element [x]'s part of a matrix's scan: its slot made not finite where
   it is NaN or infinite, its largest part's magnitude into the maximum,
   whose bits order as the magnitudes do. */
template <class T> D void scan_one(slots *sl, int slot, T x) {
  typedef typename real_of<T>::R R;
  R nan = (re(x) - re(x)) + (im(x) - im(x));
  if (nan != 0) shared_and(&sl->finite[slot], 0);
  R m = fmax(fabs(re(x)), fabs(im(x)));
  if (m == m) shared_max(&sl->big[slot], bits_of(m));
}

template <class T> D T nan_of() {
  typedef typename real_of<T>::R R;
  R n = (R)NAN;
  return elt<T>(n, n);
}


/* Eigh */

/* Shared memory per matrix: a, v, the round's α and β per index (T),
   partner and rank per index (int), new diagonal (R). */

/* w and, where [v] is not NULL, v of the [nb] Hermitian n × n matrices
   at [a], 1 ≤ n ≤ 32, a matrix that still rotates after [sweeps] sweeps
   NaN: 60 but in tests (NX_SP_SWEEPS), as Jacobi converges
   quadratically, in about 6 to 12 sweeps here; xGESVJ allows 30. Launch
   NT threads a block, any grid, eigh_smem bytes of dynamic shared
   memory. */
template <class T>
D void eigh_jacobi(const T *a, typename real_of<T>::R *w, T *v,
                   int64_t nb, int n, int sweeps) {
  typedef typename real_of<T>::R R;
  extern SHARED __attribute__((aligned(16))) unsigned char smem[];
  static SHARED slots sl;
  const int nn = n * n, per = sp_eigh_per(n), g = NT / per;
  const int slot = tid() / g, lt = tid() % g;
  const int np = n + (n & 1);
  T *A = (T *)smem + (size_t)slot * (2 * nn + 2 * n), *V = A + nn,
    *al = V + nn, *be = al + n;
  int *ints = (int *)((T *)smem + (size_t)per * (2 * nn + 2 * n));
  int *pa = ints + slot * n;
  R *dn = (R *)(ints + per * n + (per * n & 1)) + slot * n;
  const R eps = lim<R>::eps(), tiny = lim<R>::tiny();
  const R rmin = sqrt(tiny / (2 * eps)), rmax = 1 / rmin;
  for (int64_t base = (int64_t)bid_x() * per; base < nb;
       base += (int64_t)ngx() * per) {
    const int64_t b = base + slot;
    const bool live = slot < per && b < nb;
    barrier();
    if (tid() < per) {
      sl.finite[tid()] = 1;
      sl.rotated[tid()] = 0;
      sl.failed[tid()] = 0;
      sl.big[tid()] = 0;
    }
    barrier();
    /* The lower triangle and the diagonal's real parts, which alone are
       read, and the upper triangle their conjugates. */
    if (live)
      #pragma unroll 1
      for (int k = lt; k < nn; k += g) {
        int i = k / n, j = k % n;
        if (i < j) continue;
        T x = a[(size_t)b * nn + k];
        if (i == j) x = elt<T>(re(x));
        scan_one(&sl, slot, x);
        A[k] = x;
        A[j * n + i] = conj(x);
        if (v) {
          V[k] = elt<T>((R)(i == j));
          if (i != j) V[j * n + i] = elt<T>((R)0);
        }
      }
    barrier();
    const int e = scale_exp(of_bits<R>(sl.big[slot]), rmin, rmax);
    const bool run = live && sl.finite[slot];
    if (run && e != 0)
      #pragma unroll 1
      for (int k = lt; k < nn; k += g) A[k] = scaled(A[k], e);
    bool go = true;
    #pragma unroll 1
    for (int sweep = 0; go; sweep++) {
      #pragma unroll 1
      for (int r = 0; r < np - 1; r++) {
        barrier();
        if (run && lt < np / 2) {
          int p, q;
          pair_of(r, lt, np, &p, &q);
          if (q < n) {
            R x = re(A[p * n + p]), z = re(A[q * n + q]);
            T y = A[p * n + q];
            R gy = mag(y);
            pa[p] = pa[q] = -1;
            if (gy > tiny && gy > eps * sqrt(fabs(x)) * sqrt(fabs(z))) {
              R c, t;
              rotation(x, z, y, gy, &c, &be[p], &be[q], &t);
              al[p] = al[q] = elt<T>(c);
              pa[p] = q;
              pa[q] = p;
              dn[p] = x - t * gy;
              dn[q] = z + t * gy;
              sl.rotated[slot] = 1;
            }
          } else if (p < n)
            pa[p] = -1;
        }
        barrier();
        /* a ← Jᴴ a J and v ← v J, each element from the old ones; a
           rotated pair's coupling is 0 and its diagonal the rotation's. */
        T na[ROW], nv[ROW];
        if (run) {
          SP_ROWS(k, c, lt, nn, g) {
            int i = k / n, j = k % n, pi = pa[i], pj = pa[j];
            T hi = A[k], hp = hi;
            if (pi >= 0) hp = A[pi * n + j];
            if (pj >= 0) {
              hi = al[j] * hi + be[j] * A[i * n + pj];
              if (pi >= 0) hp = al[j] * hp + be[j] * A[pi * n + pj];
            }
            T x = pi >= 0 ? conj(al[i]) * hi + conj(be[i]) * hp : hi;
            if (pi >= 0 && j == pi) x = elt<T>((R)0);
            if (pi >= 0 && j == i) x = elt<T>(dn[i]);
            na[c] = x;
            if (v)
              nv[c] = pj >= 0 ? al[j] * V[k] + be[j] * V[i * n + pj] : V[k];
          }
        }
        barrier();
        if (run) {
          SP_ROWS(k, c, lt, nn, g) {
            A[k] = na[c];
            if (v) V[k] = nv[c];
          }
        }
      }
      barrier();
      const int mine = run && sl.rotated[slot];
      go = barrier_or(mine);
      if (go && sweep + 1 >= sp_sweeps(sweeps)) {
        if (mine && lt == 0) sl.failed[slot] = 1;
        go = false;
      }
      if (tid() < per) sl.rotated[tid()] = 0;
    }
    barrier();
    const bool ok = run && !sl.failed[slot];
    /* Ascending, ties in index order, and v's columns with them, each
       normalised: a rotation of angle t below √u has c = 1 in floating
       point and lengthens its two columns by 1 + t²/2, always longer. */
    if (ok)
      #pragma unroll 1
      for (int i = lt; i < n; i += g) {
        R x = re(A[i * n + i]);
        int rank = 0;
        #pragma unroll 1
        for (int j = 0; j < n; j++) {
          R y = re(A[j * n + j]);
          rank += y < x || (y == x && j < i);
        }
        dn[i] = x;
        pa[i] = rank;
        if (!v) continue;
        sumsq<R> sum;
        #pragma unroll 1
        for (int j = 0; j < n; j++) sum.sq(V[j * n + i]);
        R norm = sqrt(sum.get());
        #pragma unroll 1
        for (int j = 0; j < n; j++) V[j * n + i] = V[j * n + i] / norm;
      }
    barrier();
    if (live && !ok) {
      #pragma unroll 1
      for (int k = lt; k < n; k += g) w[(size_t)b * n + k] = (R)NAN;
      #pragma unroll 1
      for (int k = lt; v && k < nn; k += g)
        v[(size_t)b * nn + k] = nan_of<T>();
    }
    if (ok) {
      #pragma unroll 1
      for (int i = lt; i < n; i += g)
        w[(size_t)b * n + pa[i]] = scaled(dn[i], -e) + (R)0;
      #pragma unroll 1
      for (int k = lt; v && k < nn; k += g)
        v[(size_t)b * nn + k - k % n + pa[k % n]] = V[k];
    }
  }
}

/* Svd */

/* At every lane of an aligned group of [w] lanes, w a power of two at
   most a warp, the group's maximum or sum of [x] by one tree: lane l
   takes lane l + o's, o from w / 2 down to 1, and every lane the
   group's first lane's. */
template <class R> D R group_max(R x, int w) {
  #pragma unroll 1
  for (int o = w / 2; o > 0; o >>= 1) x = fmax(x, lane_down(x, o));
  return lane_lead(x, w);
}
template <class R> D R group_sum(R x, int w) {
  #pragma unroll 1
  for (int o = w / 2; o > 0; o >>= 1) x += lane_down(x, o);
  return lane_lead(x, w);
}
template <class R> D cx<R> group_sum(cx<R> x, int w) {
  return {group_sum(x.re, w), group_sum(x.im, w)};
}

/* Shared memory per matrix: g (M × K) and v (K × K), column-major, so
   that a pair's lanes read a column's consecutive words; u (M × M), α
   and β per column, a projection per row (T); rank and its inverse per
   column (int); norms per column and weights per row (R). */

/* s and, where [u] is not NULL, u and vh of the [nb] m × n matrices at
   [a], 1 ≤ m, n ≤ 32, [uc] the columns of u and [vr] the rows of vh
   (reduced or complete), a matrix past [sweeps] sweeps NaN as in
   eigh_jacobi. g is a, or aᴴ where a is wide, M × K. Launch NT threads a
   block, any grid, svd_smem bytes of dynamic shared memory. */
template <class T>
D void svd_jacobi(const T *a, typename real_of<T>::R *s, T *u, T *vh,
                  int64_t nb, int m, int n, int uc, int vr, int sweeps) {
  typedef typename real_of<T>::R R;
  extern SHARED __attribute__((aligned(16))) unsigned char smem[];
  static SHARED slots sl;
  const bool wide = m < n, vec = u != NULL;
  const int M = wide ? n : m, K = wide ? m : n, mk = M * K;
  /* The columns of g's left factor the call stores: u's, or vh's rows. */
  const int gc = wide ? vr : uc;
  const int per = sp_svd_per(m, n, sizeof(T), sizeof(R)), g = NT / per;
  const int slot = tid() / g, lt = tid() % g;
  const int np = K + (K & 1);
  /* A pair's lanes: an aligned group of [w], a power of two that divides
     g, at most a warp and M's power of two, np / 2 of them within g;
     [pi] the group's pair. */
  int w = 1;
  while (2 * w * (np / 2) <= g && g % (2 * w) == 0 && w < 32 && w < M)
    w <<= 1;
  const int pi = lt / w, l = lt % w;
  const size_t span = sp_svd_span(M, K);
  T *G = (T *)smem + slot * span, *V = G + mk, *U = V + K * K,
    *al = U + M * M, *be = al + K, *pr = be + K;
  int *ints = (int *)((T *)smem + per * span);
  int *pa = ints + slot * 2 * K, *iv = pa + K;
  R *sg = (R *)(ints + per * 2 * K) + slot * (K + M), *sc = sg + K;
  const R eps = lim<R>::eps(), tiny = lim<R>::tiny();
  const R small = sqrt(tiny) / (2 * eps);
  /* xGESVJ's tolerance, √M u, and its test of convergence: a sweep
     whose cosines all lie below √K tol and for which K max cs max |t|
     lies below tol has converged. Rounding can hold a pair's cosine just
     above tol, where a rotation of a few ulps gives it back sweep after
     sweep. A sweep whose rotations all have cosines at most [near] and
     tangents at most [slight] meets the test, and asks for no other.
     A rotation's own rounding moves each of its columns by up to 2 u of
     its norm, which leaves their cosine up to 4 u: [near] is at least
     that, else a 2 × 2 pair can trade such rotations until the limit. */
  const R tol = sqrt((R)M) * eps, near = fmax(sqrt((R)K) * tol, 4 * eps);
  const R slight = 1 / (K * sqrt((R)K));
  /* A thread's elements of g and v in the rounds, from lt by g: the
     first's row and column and the step between them, so that the
     rounds divide nothing. */
  const int gi0 = lt % M, gj0 = lt / M, gdi = g % M, gdj = g / M;
  const int vi0 = lt % K, vj0 = lt / K, vdi = g % K, vdj = g / K;
  for (int64_t base = (int64_t)bid_x() * per; base < nb;
       base += (int64_t)ngx() * per) {
    const int64_t b = base + slot;
    const bool live = slot < per && b < nb;
    barrier();
    if (tid() < per) {
      sl.finite[tid()] = 1;
      sl.rotated[tid()] = 0;
      sl.failed[tid()] = 0;
      sl.done[tid()] = 0;
      sl.big[tid()] = 0;
    }
    barrier();
    if (live) {
      #pragma unroll 1
      for (int k = lt; k < mk; k += g) {
        int i = k / n, j = k % n;
        T x = a[(size_t)b * mk + k];
        scan_one(&sl, slot, x);
        if (wide)
          G[k] = conj(x);
        else
          G[j * M + i] = x;
      }
      #pragma unroll 1
      for (int k = lt; vec && k < K * K; k += g)
        V[k] = elt<T>((R)(k / K == k % K));
    }
    barrier();
    const int e = scale_exp(of_bits<R>(sl.big[slot]), small, 1 / small);
    /* A column of norm at most [keep], u times the scaled matrix's
       largest part, is completed, not rotated. On a matrix of lower rank,
       rotations leave rounding of about u ‖a‖ in the columns that span
       nothing, and each sweep shrinks it by only some orders of
       magnitude: carried down to the least normal number, it takes more
       sweeps than the limit. Completing K such columns moves a by at
       most 2 √K u ‖a‖_F, within the bound. [keep] is at least u [small],
       so a column above it has normal digits to divide by. */
    const R keep = eps * scaled(of_bits<R>(sl.big[slot]), e);
    const bool run = live && sl.finite[slot];
    if (run && e != 0)
      #pragma unroll 1
      for (int k = lt; k < mk; k += g) G[k] = scaled(G[k], e);
    bool go = true;
    #pragma unroll 1
    for (int sweep = 0; go; sweep++) {
      /* Whether the matrix still sweeps: not once a sweep of its own has
         rotated only within rounding's reach. */
      const bool act = run && !sl.done[slot];
      #pragma unroll 1
      for (int r = 0; r < np - 1; r++) {
        barrier();
        /* The pair's cosine from the columns each scaled by the power
           of 2 of its largest part, so that no square under- or
           overflows; the rotation from it and the norms' ratio
           (xGESVJ). Every lane of a warp reaches the shuffles; a group's
           lanes find the same values and its first lane writes. */
        int p = 0, q = 0;
        const bool on = act && pi < np / 2;
        if (on) pair_of(r, pi, np, &p, &q);
        const bool two = on && q < K;
        R sp = 0, sq = 0, x = 0, z = 0;
        T y = elt<T>((R)0);
        #pragma unroll 1
        for (int i = two ? l : M; i < M; i += w) {
          sp = fmax(sp, part(G[p * M + i]));
          sq = fmax(sq, part(G[q * M + i]));
        }
        sp = group_max(sp, w);
        sq = group_max(sq, w);
        const bool both = two && sp > 0 && sq > 0;
        const int ep = both ? ilogb(sp) : 0, eq = both ? ilogb(sq) : 0;
        #pragma unroll 1
        for (int i = both ? l : M; i < M; i += w) {
          T gp = scaled(G[p * M + i], -ep), gq = scaled(G[q * M + i], -eq);
          x += abs2(gp);
          z += abs2(gq);
          y += conj(gp) * gq;
        }
        x = group_sum(x, w);
        z = group_sum(z, w);
        y = group_sum(y, w);
        if (on && l == 0) {
          if (p < K) pa[p] = -1;
          if (two) pa[q] = -1;
          if (both) {
            const R vp = scaled(sqrt(x), ep), vq = scaled(sqrt(z), eq);
            const R cs = mag(y) / (sqrt(x) * sqrt(z));
            /* A column at most [keep] is completed, not rotated: its
               singular value is its norm. */
            if (cs > tol && fmin(vp, vq) > keep) {
              R tau = (vq / vp - vp / vq) / (2 * cs);
              R t = (tau >= 0 ? (R)1 : (R)-1) /
                    (fabs(tau) + hypot((R)1, tau));
              if (t != 0) {
                R c = 1 / hypot((R)1, t), s = t * c;
                T e = cdiv(y, elt<T>(mag(y)));
                be[p] = elt<T>(-s) * conj(e);
                be[q] = elt<T>(s) * e;
                al[p] = al[q] = elt<T>(c);
                pa[p] = q;
                pa[q] = p;
                if (cs > near || fabs(t) > slight) sl.rotated[slot] = 1;
              }
            }
          }
        }
        barrier();
        /* g ← g J and v ← v J. */
        T ng[ROW], nv[ROW];
        if (act) {
          int i = gi0, j = gj0, vi = vi0, vj = vj0;
          SP_ROWS(k, c, lt, mk, g) {
            const int pj = pa[j];
            ng[c] = pj >= 0 ? al[j] * G[k] + be[j] * G[pj * M + i] : G[k];
            if (vec && k < K * K) {
              const int pv = pa[vj];
              nv[c] = pv >= 0 ? al[vj] * V[k] + be[vj] * V[pv * K + vi] : V[k];
            }
            i += gdi, j += gdj, vi += vdi, vj += vdj;
            if (i >= M) i -= M, j++;
            if (vi >= K) vi -= K, vj++;
          }
        }
        barrier();
        if (act) {
          SP_ROWS(k, c, lt, mk, g) {
            G[k] = ng[c];
            if (vec && k < K * K) V[k] = nv[c];
          }
        }
      }
      barrier();
      const int mine = act && sl.rotated[slot];
      if (act && !mine && lt == 0) sl.done[slot] = 1;
      go = barrier_or(mine);
      if (go && sweep + 1 >= sp_sweeps(sweeps)) {
        if (mine && lt == 0) sl.failed[slot] = 1;
        go = false;
      }
      if (tid() < per) sl.rotated[tid()] = 0;
    }
    barrier();
    const bool ok = run && !sl.failed[slot];
    /* The singular values, each column's norm, and v's columns
       normalised, as eigh's are; both norms by compensated sums. */
    if (ok)
      #pragma unroll 1
      for (int j = lt; j < K; j += g) {
        R sj = 0;
        sumsq<R> x;
        #pragma unroll 1
        for (int i = 0; i < M; i++) sj = fmax(sj, part(G[j * M + i]));
        #pragma unroll 1
        for (int i = 0; i < M && sj > 0; i++) x.sq(G[j * M + i] / sj);
        sg[j] = sj * sqrt(x.get());
        if (!vec) continue;
        sumsq<R> y;
        #pragma unroll 1
        for (int i = 0; i < K; i++) y.sq(V[j * K + i]);
        R norm = sqrt(y.get());
        #pragma unroll 1
        for (int i = 0; i < K; i++) V[j * K + i] = V[j * K + i] / norm;
      }
    barrier();
    /* Descending, ties in index order. */
    if (ok)
      #pragma unroll 1
      for (int j = lt; j < K; j += g) {
        int rank = 0;
        #pragma unroll 1
        for (int i = 0; i < K; i++)
          rank += sg[i] > sg[j] || (sg[i] == sg[j] && i < j);
        pa[j] = rank;
        iv[rank] = j;
      }
    barrier();
    /* u's columns, those whose norm exceeds [keep]. */
    int kept = 0;
    #pragma unroll 1
    for (int j = 0; ok && j < K; j++) kept += sg[j] > keep;
    if (ok && vec)
      #pragma unroll 1
      for (int k = lt; k < mk; k += g) {
        int i = k % M, j = k / M;
        if (sg[j] > keep) U[i * M + pa[j]] = G[k] / sg[j];
      }
    /* Columns [kept, gc) of g's left factor: e_i less its projection on
       the columns before, twice, normalised, i the row those columns
       weigh least, the first of equals (Gram-Schmidt completion). Every
       group runs gc steps, so that the block's barriers match. */
    #pragma unroll 1
    for (int c = 0; vec && c < gc; c++) {
      const bool mine = ok && c >= kept && lt < M;
      barrier();
      if (mine) {
        R x = 0;
        #pragma unroll 1
        for (int j = 0; j < c; j++) x += abs2(U[lt * M + j]);
        sc[lt] = x;
      }
      barrier();
      T x = elt<T>((R)0);
      if (mine) {
        int best = 0;
        #pragma unroll 1
        for (int i = 1; i < M; i++)
          if (sc[i] < sc[best]) best = i;
        x = elt<T>((R)(lt == best));
        #pragma unroll 1
        for (int j = 0; j < c; j++) x -= U[lt * M + j] * conj(U[best * M + j]);
      }
      barrier();
      if (mine) U[lt * M + c] = x;
      barrier();
      if (mine && lt < c) {
        T d = elt<T>((R)0);
        #pragma unroll 1
        for (int i = 0; i < M; i++) d += conj(U[i * M + lt]) * U[i * M + c];
        pr[lt] = d;
      }
      barrier();
      if (mine) {
        x = U[lt * M + c];
        #pragma unroll 1
        for (int j = 0; j < c; j++) x -= U[lt * M + j] * pr[j];
      }
      barrier();
      if (mine) U[lt * M + c] = x;
      barrier();
      R nrm = 0;
      #pragma unroll 1
      for (int i = 0; mine && i < M; i++) nrm += abs2(U[i * M + c]);
      barrier();
      if (mine) U[lt * M + c] = x / sqrt(nrm);
    }
    barrier();
    const int64_t K64 = K;
    if (live && !ok) {
      #pragma unroll 1
      for (int k = lt; k < K; k += g) s[b * K64 + k] = (R)NAN;
      #pragma unroll 1
      for (int k = lt; vec && k < m * uc; k += g)
        u[(size_t)b * m * uc + k] = nan_of<T>();
      #pragma unroll 1
      for (int k = lt; vec && k < vr * n; k += g)
        vh[(size_t)b * vr * n + k] = nan_of<T>();
    }
    if (!ok) continue;
    #pragma unroll 1
    for (int j = lt; j < K; j += g)
      s[b * K64 + pa[j]] = scaled(sg[j], -e) + (R)0;
    if (!vec) continue;
    /* Tall: u = U and vh = Vᴴ. Wide: u = V and vh = Uᴴ. */
    #pragma unroll 1
    for (int k = lt; k < m * uc; k += g) {
      int i = k / uc, j = k % uc;
      u[(size_t)b * m * uc + k] = wide ? V[iv[j] * K + i] : U[i * M + j];
    }
    #pragma unroll 1
    for (int k = lt; k < vr * n; k += g) {
      int i = k / n, j = k % n;
      vh[(size_t)b * vr * n + k] =
          wide ? conj(U[j * M + i]) : conj(V[iv[i] * K + j]);
    }
  }
}

