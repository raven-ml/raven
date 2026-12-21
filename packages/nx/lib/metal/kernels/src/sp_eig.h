/*---------------------------------------------------------------------------
   Copyright (c) 2026 The Raven authors. All rights reserved.
   SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*/

/* eig: a v = v diag w for general square matrices, as LAPACK's xGEEV
   computes it, one group a matrix, and the Hessenberg reduction's
   products over the GPU.

   a is balanced (xGEBAL), scaled into a safe range by a power of 2,
   reduced to the upper Hessenberg H = Qᴴ a Q (xGEHRD), Z = Q formed
   (xORGHR), then H = Z S Zᴴ in Schur form by the implicit QR iteration
   (xLAHQR): single shifts on complex numbers, Francis double shifts on
   reals, where each complex conjugate pair of eigenvalues stays a 2 x 2
   block in standard form (xLANV2), so that the pair is exactly
   conjugate. The eigenvectors X of S come by back substitution
   (xTREVC3), one thread an eigenvalue (eig_vectors), v = Z X by the
   contraction's product, then eig_finish undoes the balancing and gives
   each column unit norm, its element of largest magnitude real.

   The steps run as launches of bounded work, each keeping its state in
   the workspace:

     eig_in      a into H, flushed, balanced and scaled; Z = I, in the
     .. eig_scale  seven steps of balancing's comment below
     eig_hd      a step of a Hessenberg panel, after the products of
                 the panels before it
     eig_vcopy   a Hessenberg panel's reflectors, for Z's block
                 reflector, the last panel first
     eig_clear   H zeroed below its subdiagonal, the multishift QR's
                 start
     eig_qr      at most q QR sweeps, then the state saved
     eig_drain   the updates far from the multishift QR's windows that
                 a launch of eig_qr logged, over the GPU, before the
                 next launch of it
     eig_w       w, and NaN for a matrix whose iteration failed; for
                 tests, the counts of the stops that ended the
                 multishift QR's launches

   Z lives in v's memory, its matrix's first n² elements of T,
   column-major, until eig_finish overwrites it. eig_in and eig_rows are
   the steps that read a, and eig_scale's Z = I, after them, the first
   that writes v, so a v that shares a's memory gives the same results.

   No value depends on where a launch ends: a launch reads every value
   it needs from the workspace, and the sweeps' state is the loop's own.

   Every thread of a group runs the same control flow and computes the
   same scalars from the same memory; loops over rows or columns split
   among the threads, and the group's reductions combine in one fixed
   tree. So the bits depend on the matrix and the group size alone,
   NX_SP_HALF.

   The QR iteration's limit is a total of 30 max(10, h) sweeps per
   matrix, not per eigenvalue, h = hi − lo + 1 (30 is [itq], smaller in
   tests): a matrix that does not converge stops after a bounded number
   of launches.

   Workspace a matrix, [per] bytes apart, column-major (element (i, j)
   at x[i + j n]): H of n² elements, Z X row-major in its place for
   eig_finish; the scratch (eig_scratch); τ of n elements, the
   Hessenberg panel's Y and V of n x NX_SP_TNB and its T of NX_SP_TNB x
   NX_SP_TNB; for each index scale, wr, wi, column norms; balancing's
   counts, n words; four words (ok, the scale's exponent, lo, hi) and
   the state of balancing and the iteration, NX_SP_EIG_STATE words; then
   from the next 16 bytes X, n x NX_SP_TNB without the vectors, and with
   them X's block and one Y block, or two past one block of columns
   (eig_bw), n x (eig_bw + 1) each.

   This follows nx.amd's sp_eig.h. */

#ifndef NX_METAL_SP_EIG_H
#define NX_METAL_SP_EIG_H

#include "sp_bd.h"
#include "sp_block.h"

namespace sp {

#define KEXSH 10

/* Four values in registers, read by index. */
struct four {
  cf v0, v1, v2, v3;
  cf operator[](int i) const thread {
    cf x = v3;
    if (i == 0) x = v0;
    if (i == 1) x = v1;
    if (i == 2) x = v2;
    return x;
  }
};

/* The multishift QR's one product of a factor's terms, which the group
   and the GPU's strips both apply, so that no bit follows which of them
   applies a factor to an entry: an output is u_0 x_0 + u_1 x_1 + … over
   its terms in ascending order, the first a product and each later one
   fused into the sum, fma(u_t, x_t, y). A complex term is two fma a
   part, re: +u.re x.re then −u.im x.im, im: +u.re x.im then +u.im x.re,
   and the first term the same from a product, so that a real term is
   the complex one with zero imaginary parts. Every caller keeps an
   output's terms in that order, whatever outputs it interleaves. */
static inline float ms_first(float u, float x) { return u * x; }
static inline float ms_term(float y, float u, float x) {
  return fma_(u, x, y);
}
static inline cf ms_first(cf u, cf x) {
  return C(fma_(-u.im, x.im, u.re * x.re), fma_(u.im, x.re, u.re * x.im));
}
static inline cf ms_term(cf y, cf u, cf x) {
  return C(fma_(-u.im, x.im, fma_(u.re, x.re, y.re)),
           fma_(u.im, x.re, fma_(u.re, x.im, y.im)));
}

/* The product over [terms] terms, u's [us] and x's [xs] elements apart,
   u read conjugated where [cj]: one output at a time. */
template <class T, class P, class Q>
static inline T ms_dot(P u, int us, Q x, int xs, int terms, bool cj) {
  T y = ms_first(cj ? conj(T(u[0])) : T(u[0]), T(x[0]));
  for (int t = 1; t < terms; t++)
    y = ms_term(y, cj ? conj(T(u[t * us])) : T(u[t * us]), T(x[t * xs]));
  return y;
}

template <class T> struct eig_ws {
  device T *h, *z, *x;
  device uchar *s;
  device int *perm;
  device T *tau, *y, *v, *tt;
  device float *scale, *wr, *wi, *cn;
  device int *cnt, *ok, *st;
};

/* The scratch's users take it one at a time: isolation's permutation
   of a's rows and columns, n words; past order MS_NMIN, the multishift QR's log
   (ms_log), MS_LOGN entries of MS_LOGW words, then at most MS_LOGN
   factors of order MS_KDU, within 8 n² bytes; and the back
   substitution's exponent table and, past EIG_VB rows, P, a row of
   NX_SP_HALF a column of a block of columns (eig_block). */
#define MS_NMIN 75
#define MS_LOGN 128
#define MS_LOGW 8
#define MS_KDU 32
#define EIG_VB (NX_SP_HALF - 1)
#define EIG_BW 512

/* The columns of the back substitution's blocks, from the right: n − k bw
   down to n − (k + 1) bw or 0, and the column before, which a pair may
   share with the block to its left. */
static inline int eig_bw(int n) { return metal::min(n, EIG_BW); }

/* The exponent table's words: a block's columns ⌈n / EIG_VB⌉, rounded up
   to 4. */
static inline ulong eig_scale_words(int n) {
  return ((ulong(eig_bw(n) + 1) * ((n + EIG_VB - 1) / EIG_VB)) + 3) &
         ~ulong(3);
}

/* The log's factors' elements of [tb] bytes, past order MS_NMIN. */
static inline long eig_log_cap(int n, int tb) {
  const long all = (long(n) * n * 8 - MS_LOGN * MS_LOGW * 4) / tb;
  return metal::min(all, long(MS_LOGN) * MS_KDU * MS_KDU);
}

/* The scratch's bytes, the most of its users', rounded up to 16. */
static inline ulong eig_scratch(int n, int tb) {
  const ulong perm = ulong(n) * 4;
  const ulong log =
      n > MS_NMIN ? MS_LOGN * MS_LOGW * 4 + ulong(eig_log_cap(n, tb)) * tb : 0;
  const ulong subst =
      eig_scale_words(n) * 4 +
      (n > EIG_VB ? ulong(NX_SP_HALF) * (eig_bw(n) + 1) * tb : 0);
  return (metal::max(metal::max(perm, log), subst) + 15) & ~ulong(15);
}

/* Matrix [b]'s workspace, its Z in [v] where given, [tb] an element's
   bytes: a step of parts alone takes its format's workspace as T =
   float. */
template <class T>
static inline eig_ws<T> eig_of(device uchar *base, long b, int n, ulong per,
                               device float *v = nullptr,
                               int tb = sizeof(T)) {
  eig_ws<T> ws;
  const ulong nn = ulong(n) * n;
  device uchar *p = base + ulong(b) * per;
  ws.h = (device T *)p;
  ws.z = v ? (device T *)(v + 2 * ulong(b) * nn) : nullptr;
  ws.s = p + nn * tb;
  ws.perm = (device int *)ws.s;
  ws.tau = (device T *)(ws.s + eig_scratch(n, tb));
  ws.y = (device T *)((device uchar *)ws.tau + ulong(n) * tb);
  ws.v = (device T *)((device uchar *)ws.y + ulong(n) * NX_SP_TNB * tb);
  ws.tt = (device T *)((device uchar *)ws.v + ulong(n) * NX_SP_TNB * tb);
  ws.scale = (device float *)((device uchar *)ws.tt +
                              ulong(NX_SP_TNB) * NX_SP_TNB * tb);
  ws.wr = ws.scale + n;
  ws.wi = ws.wr + n;
  ws.cn = ws.wi + n;
  ws.cnt = (device int *)(ws.cn + n);
  ws.ok = ws.cnt + n;
  ws.st = ws.ok + 4;
  const ulong xo = (device uchar *)(ws.st + NX_SP_EIG_STATE) - p;
  ws.x = (device T *)(p + ((xo + 15) & ~ulong(15)));
  return ws;
}

/* Balancing (xGEBAL 'B'): rows and columns that isolate an eigenvalue
   swapped to the ends, then rows and columns [lo, hi] scaled by powers
   of 2 until each row's and column's norms are within 5% of balanced, or
   for at most [passes] passes: a matrix that needs more keeps the scales
   they reach, a similarity all the same. scale takes, outside [lo, hi],
   the index each was swapped with, inside, its scale.

   It runs as launches of bounded work, its state in the workspace:

     eig_in      a into H, flushed, column-major; each row's NaN test
     eig_count   each row's nonzeros off the diagonal
     eig_iso     at most q isolations of a row, then of a column
     eig_colcnt  each column's nonzeros off the diagonal in rows [k, l]
     eig_perm    isolation's permutation of a's rows and columns
     eig_rows    at most q rows of the scaling's passes, into D alone
     eig_big     D applied to each column, and its largest part
     eig_scale   H scaled into the safe range, τ zeroed, Z = I

   Isolation keeps each row's (then column's) count of nonzeros off the
   diagonal within the active block, and updates it as a swap exchanges
   two counts and a dropped column (row) removes its elements: the row
   it finds is the one xGEBAL's scan finds, in O(n) a step. */
template <class T>
static inline void swap_cols(grp g, device T *a, int n, int i, int j,
                             int rows) {
  for (int p = g.tid; p < rows; p += g.nthr) {
    const T x = M(a, p, i);
    M(a, p, i) = M(a, p, j);
    M(a, p, j) = x;
  }
}
template <class T>
static inline void swap_rows(grp g, device T *a, int n, int i, int j, int c0) {
  for (int p = c0 + g.tid; p < n; p += g.nthr) {
    const T x = M(a, i, p);
    M(a, i, p) = M(a, j, p);
    M(a, j, p) = x;
  }
}

/* Whether x counts as a nonzero: xGEBAL's test on flushed H, so −0 is
   zero, NaN is not, and a complex value is zero only where both parts
   are. */
template <class T> static inline int nonzero(T x) {
  return !(x == elt<T>(0));
}

/* In: row r of a, row-major, flushed into H, column-major; the row's
   NaN test, a sum of x − x terms, into wr[r]. Row 0's group starts
   balancing. A group a row, unit b n + r. */
template <class T>
static inline void eig_in(grp g, long gx, long ngx, threadgroup float *sh,
                          device const T *a, device uchar *wsp, int n,
                          ulong per, long first, long count) {
  const int t = g.tid, nt = g.nthr;
  const bool small = is_small(count);
  for (long u = first + gx; u < count; u += ngx) {
    long b = u;
    const int r = int(split(b, n, small));
    const eig_ws<T> ws = eig_of<T>(wsp, b, n, per);
    device const T *ar = a + (ulong(b) * n + ulong(r)) * ulong(n);
    float nan = 0;
    for (int c = t; c < n; c += nt) {
      const T x = flush(T(ar[c]));
      nan += (re(x) - re(x)) + (im(x) - im(x));
      M(ws.h, r, c) = x;
    }
    nan = bsum(g, nan, sh);
    if (t == 0) {
      ws.wr[r] = nan;
      if (r == 0) {
        ws.st[NX_SP_EIG_BAL] = NX_SP_BAL_START;
        ws.st[NX_SP_EIG_BK] = 0;
        ws.st[NX_SP_EIG_BL] = n - 1;
        for (int k = NX_SP_EIG_MS_ENDS; k < NX_SP_EIG_STATE; k++) ws.st[k] = 0;
      }
    }
    barrier();
  }
}

/* Count: row r's nonzeros off the diagonal. A thread a row, unit
   b n + r. */
template <class T>
static inline void eig_count(grp g, long gx, long ngx, device uchar *wsp,
                             int n, ulong per, long first, long count) {
  const bool small = is_small(count);
  for (long u = first + gx * g.nthr + g.tid; u < count; u += ngx * g.nthr) {
    long b = u;
    const int r = int(split(b, n, small));
    const eig_ws<T> ws = eig_of<T>(wsp, b, n, per);
    int c = 0;
    for (int j = 0; j < n; j++) c += j != r && nonzero(T(M(ws.h, r, j)));
    ws.cnt[r] = c;
  }
}

/* Column counts: column j's nonzeros off the diagonal in rows [k, l],
   for a matrix whose rows are isolated. A thread a column, unit
   b n + j. */
template <class T>
static inline void eig_colcnt(grp g, long gx, long ngx, device uchar *wsp,
                              int n, ulong per, long first, long count) {
  const bool small = is_small(count);
  for (long u = first + gx * g.nthr + g.tid; u < count; u += ngx * g.nthr) {
    long b = u;
    const int j = int(split(b, n, small));
    const eig_ws<T> ws = eig_of<T>(wsp, b, n, per);
    const int k = ws.st[NX_SP_EIG_BK], l = ws.st[NX_SP_EIG_BL];
    if (ws.st[NX_SP_EIG_BAL] != NX_SP_BAL_WAIT || j < k || j > l) continue;
    int c = 0;
    for (int i = k; i <= l; i++) c += i != j && nonzero(T(M(ws.h, i, j)));
    ws.cnt[j] = c;
  }
}

/* The end of isolation: [lo, hi] = [k, l] scaled from 1, the scaling's
   first pass next. */
static inline void iso_end(grp g, device float *scale, device int *ok,
                           thread int &phase, thread int &i, int k, int l) {
  for (int p = k + g.tid; p <= l; p += g.nthr) scale[p] = 1;
  if (g.tid == 0) ok[2] = k, ok[3] = l;
  phase = NX_SP_BAL_SCALE;
  i = k;
}

/* Isolation: at most [q] steps of each matrix in its rows' phase, or,
   where [cols], in its columns'. A step finds the last row of [0, l]
   alone in columns [0, l] (the first column of [k, l] alone in rows
   [k, l]) and swaps it to l (to k), or ends the phase. The first step
   tests the NaN sums: a matrix that holds one is done. One group a
   matrix; [sh] a float a thread. */
template <class T>
static inline void eig_iso(grp g, long gx, long ngx, threadgroup float *sh,
                           device uchar *wsp, int n, ulong per, int cols,
                           int q, long first, long count) {
  const int t = g.tid, nt = g.nthr;
  for (long b = first + gx; b < count; b += ngx) {
    const eig_ws<T> ws = eig_of<T>(wsp, b, n, per);
    device T *h = ws.h;
    device int *cnt = ws.cnt;
    int phase = ws.st[NX_SP_EIG_BAL], k = ws.st[NX_SP_EIG_BK],
        l = ws.st[NX_SP_EIG_BL], i = ws.st[NX_SP_EIG_BI];
    if (cols && phase == NX_SP_BAL_WAIT) phase = NX_SP_BAL_COLS;
    const int mine = cols ? NX_SP_BAL_COLS : NX_SP_BAL_ROWS;
    if (phase != mine && phase != NX_SP_BAL_START) continue;
    for (int s = 0; s < q && (phase == mine || phase == NX_SP_BAL_START);
         s++) {
      if (phase == NX_SP_BAL_START) {
        float nan = 0;
        for (int r = t; r < n; r += nt) nan += ws.wr[r];
        const bool ok = bsum(g, nan, sh) == 0;
        if (t == 0) ws.ok[0] = ok;
        if (!ok) {
          if (t == 0) ws.ok[2] = 0, ws.ok[3] = n - 1;
          phase = NX_SP_BAL_DONE;
          break;
        }
        phase = NX_SP_BAL_ROWS;
        if (n == 1) {
          iso_end(g, ws.scale, ws.ok, phase, i, k, l);
          break;
        }
      }
      if (phase == NX_SP_BAL_ROWS) {
        int found = -1;
        for (int r = t; r <= l; r += nt)
          if (cnt[r] == 0) found = metal::max(found, r);
        found = int(bmax(g, float(found), sh));
        if (found < 0) {
          phase = NX_SP_BAL_WAIT;
          break;
        }
        if (t == 0) ws.scale[l] = float(found);
        if (found != l) {
          barrier();
          swap_cols(g, h, n, found, l, l + 1);
          barrier();
          swap_rows(g, h, n, found, l, k);
          barrier();
          if (t == 0) {
            const int c = cnt[found];
            cnt[found] = cnt[l];
            cnt[l] = c;
          }
        }
        barrier();
        if (l == 0) {
          if (t == 0) ws.ok[2] = 0, ws.ok[3] = 0;
          phase = NX_SP_BAL_DONE;
          break;
        }
        l--;
        for (int r = t; r <= l; r += nt) cnt[r] -= nonzero(T(M(h, r, l + 1)));
        barrier();
        continue;
      }
      int found = n;
      for (int j = k + t; j <= l; j += nt)
        if (cnt[j] == 0) found = metal::min(found, j);
      found = -int(bmax(g, float(-found), sh));
      if (found > l) {
        iso_end(g, ws.scale, ws.ok, phase, i, k, l);
        break;
      }
      if (t == 0) ws.scale[k] = float(found);
      if (found != k) {
        barrier();
        swap_cols(g, h, n, found, k, l + 1);
        barrier();
        swap_rows(g, h, n, found, k, k);
        barrier();
        if (t == 0) {
          const int c = cnt[found];
          cnt[found] = cnt[k];
          cnt[k] = c;
        }
      }
      barrier();
      k++;
      for (int j = k + t; j <= l; j += nt) cnt[j] -= nonzero(T(M(h, k - 1, j)));
      barrier();
    }
    barrier();
    if (t == 0) {
      ws.st[NX_SP_EIG_BAL] = phase;
      ws.st[NX_SP_EIG_BK] = k;
      ws.st[NX_SP_EIG_BL] = l;
      ws.st[NX_SP_EIG_BI] = i;
      ws.st[NX_SP_EIG_BPASS] = 0;
      ws.st[NX_SP_EIG_BNOCONV] = 0;
    }
    barrier();
  }
}

/* Row and column p's exponent in D: scale's, within [k, l] where it
   holds powers of 2, and 0 outside, where it holds isolation's indices,
   or for a block of one row, which no pass scales. */
static inline int dexp(device const float *scale, int k, int l, int p) {
  return p < k || p > l || k == l ? 0 : ilogb_(scale[p]);
}

/* Permutation: π with H(i, j) = a(π(i), π(j)) flushed wherever scaling
   reads H's rows, row i of [lo, hi] at columns from lo, which every swap
   of isolation exchanged whole. The swaps compose in the order isolation
   made them, rows' from n − 1 down, then columns' from 0 up: swap s
   exchanges π's entries at its two indices. A group a matrix, its first
   thread composing, unit b. */
template <class T>
static inline void eig_perm(grp g, long gx, long ngx, device uchar *wsp,
                            int n, ulong per, long first, long count) {
  for (long b = first + gx; b < count; b += ngx) {
    const eig_ws<T> ws = eig_of<T>(wsp, b, n, per);
    if (ws.st[NX_SP_EIG_BAL] != NX_SP_BAL_SCALE) continue;
    for (int p = g.tid; p < n; p += g.nthr) ws.perm[p] = p;
    barrier();
    const int lo = ws.ok[2], hi = ws.ok[3];
    if (g.tid == 0) {
      auto swap = [&](int i) {
        const int k = int(ws.scale[i]), x = ws.perm[i];
        ws.perm[i] = ws.perm[k];
        ws.perm[k] = x;
      };
      for (int i = n - 1; i > hi; i--) swap(i);
      for (int i = 0; i < lo; i++) swap(i);
    }
    barrier();
  }
}

/* Scaling: at most [q] steps of each matrix in its scaling, a step row i
   of [k, l] as xGEBAL scales it, or, past l, the pass's end: another
   pass where this one rescaled a row and fewer than [passes] ran, else
   done. D stays in scale and H unscaled: a step reads column i from H
   and row i from a through π (eig_perm), flushed as eig_in flushes it,
   each element scaled by D⁻¹ · D as it is read, and big applies D once,
   so that each element of D⁻¹ H D is rounded once. Where eager scaling would have flushed an element in
   one pass and scaled it back in a later one, this keeps it. One group
   a matrix; [sh] and [si] a float and an int a thread. */
template <class T>
static inline void eig_rows(grp g, long gx, long ngx, threadgroup float *sh,
                            threadgroup int *si, device const T *a,
                            device uchar *wsp, int n, ulong per, int passes,
                            int q, long first, long count) {
  const int t = g.tid, nt = g.nthr;
  const float ulp = 2 * lim::eps();
  const float sfmin1 = lim::tiny() / ulp, sfmax1 = 1 / sfmin1,
              sfmin2 = sfmin1 * 2, sfmax2 = 1 / sfmin2;
  for (long b = first + gx; b < count; b += ngx) {
    const eig_ws<T> ws = eig_of<T>(wsp, b, n, per);
    if (ws.st[NX_SP_EIG_BAL] != NX_SP_BAL_SCALE) continue;
    device const T *h = ws.h;
    const int k = ws.st[NX_SP_EIG_BK], l = ws.st[NX_SP_EIG_BL];
    int i = ws.st[NX_SP_EIG_BI], pass = ws.st[NX_SP_EIG_BPASS],
        noconv = ws.st[NX_SP_EIG_BNOCONV], phase = NX_SP_BAL_SCALE;
    for (int s = 0; s < q && phase == NX_SP_BAL_SCALE; s++) {
      if (i > l) {
        if (noconv && pass + 1 < passes) {
          pass++;
          i = k;
          noconv = 0;
        } else
          phase = NX_SP_BAL_DONE;
        continue;
      }
      /* Column i of D⁻¹ H D at row p, and row i at column p from the
         copy, as eager scaling would have left them. */
      const int ei = dexp(ws.scale, k, l, i);
      auto col = [&](int p) {
        return scaled(T(M(h, p, i)), ei - dexp(ws.scale, k, l, p));
      };
      device const T *ar = a + (ulong(b) * n + ulong(ws.perm[i])) * ulong(n);
      auto row_at = [&](int p) {
        return scaled(flush(T(ar[ws.perm[p]])), dexp(ws.scale, k, l, p) - ei);
      };
      float c = bnorm_by<T>(g, l - k + 1, [&](long q) { return col(k + int(q)); },
                            sh);
      float r = bnorm_by<T>(
          g, l - k + 1, [&](long q) { return row_at(k + int(q)); }, sh);
      float best = -1;
      int bi = 0;
      for (int p = t; p <= l; p += nt)
        if (mag1(col(p)) > best) best = mag1(col(p)), bi = p;
      bi = bargmax(g, best, bi, sh, si);
      const T x = col(bi);
      best = -1;
      bi = 0;
      for (int p = k + t; p < n; p += nt)
        if (mag1(row_at(p)) > best) best = mag1(row_at(p)), bi = p;
      bi = bargmax(g, best, bi, sh, si);
      const T y = row_at(bi);
      const int row = i++;
      float ca = lapy3(re(x), im(x), 0.0f), ra = lapy3(re(y), im(y), 0.0f);
      if (c == 0 || r == 0) continue;
      float gg = r / 2, f = 1;
      const float sum = c + r;
      while (c < gg && fmax_(f, c) < sfmax2 && fmax_(ca, c) < sfmax2 &&
             fmin_(r, gg) > sfmin2 && ra > sfmin2)
        f *= 2, c *= 2, ca *= 2, r /= 2, gg /= 2, ra /= 2;
      gg = c / 2;
      while (gg >= r && fmax_(r, ra) < sfmax2 && fmin_(f, c) > sfmin2 &&
             fmin_(gg, ca) > sfmin2)
        f /= 2, c /= 2, gg /= 2, ca /= 2, r *= 2, ra *= 2;
      if (c + r >= 0.95f * sum) continue;
      const float si_ = ws.scale[row];
      if (f < 1 && si_ < 1 && f * si_ <= sfmin1) continue;
      if (f > 1 && si_ > 1 && si_ >= sfmax1 / f) continue;
      noconv = 1;
      barrier();
      if (t == 0) ws.scale[row] = si_ * f;
      barrier();
    }
    barrier();
    if (t == 0) {
      ws.st[NX_SP_EIG_BAL] = phase;
      ws.st[NX_SP_EIG_BI] = i;
      ws.st[NX_SP_EIG_BPASS] = pass;
      ws.st[NX_SP_EIG_BNOCONV] = noconv;
    }
    barrier();
  }
}

/* Big: column j of H takes D, 2^(e_j − e_i) at row i, and its largest
   part goes into wi[j]. A group a column, unit b n + j. */
template <class T>
static inline void eig_big(grp g, long gx, long ngx, threadgroup float *sh,
                           device uchar *wsp, int n, ulong per, long first,
                           long count) {
  const bool small = is_small(count);
  for (long u = first + gx; u < count; u += ngx) {
    long b = u;
    const int j = int(split(b, n, small));
    const eig_ws<T> ws = eig_of<T>(wsp, b, n, per);
    if (!ws.ok[0]) continue;
    const int k = ws.ok[2], l = ws.ok[3], ej = dexp(ws.scale, k, l, j);
    float big = 0;
    for (int i = g.tid; i < n; i += g.nthr) {
      const int e = ej - dexp(ws.scale, k, l, i);
      const T x = e == 0 ? T(M(ws.h, i, j)) : scaled(T(M(ws.h, i, j)), e);
      if (e != 0) M(ws.h, i, j) = x;
      big = fmax_(big, fmax_(fabs_(re(x)), fabs_(im(x))));
    }
    big = bmax(g, big, sh);
    if (g.tid == 0) ws.wi[j] = big;
    barrier();
  }
}

/* Scale: H's column j scaled by the exponent that brings H's largest
   part into the safe range, τ_j zeroed and, for the vectors, Z's column
   j the identity's; column 0's group writes the exponent and the QR's
   start. A group a column, unit b n + j. Balanced first, then scaled:
   xGEEV scales first, which flushes entries balancing would bring near
   the others. */
template <class T>
static inline void eig_scale(grp g, long gx, long ngx, threadgroup float *sh,
                             device uchar *wsp, device float *v, int n,
                             ulong per, long first, long count) {
  const int t = g.tid, nt = g.nthr;
  const float ulp = 2 * lim::eps();
  const bool small = is_small(count);
  for (long u = first + gx; u < count; u += ngx) {
    long b = u;
    const int j = int(split(b, n, small));
    const eig_ws<T> ws = eig_of<T>(wsp, b, n, per, v);
    const bool ok = ws.ok[0];
    int e = 0;
    if (ok) {
      float big = 0;
      for (int p = t; p < n; p += nt) big = fmax_(big, ws.wi[p]);
      big = bmax(g, big, sh);
      const float small_ = sqrt_(lim::tiny()) / ulp;
      e = scale_exp(big, small_, 1 / small_);
      for (int i = t; e != 0 && i < n; i += nt)
        M(ws.h, i, j) = scaled(T(M(ws.h, i, j)), e);
      if (t == 0) ws.tau[j] = elt<T>(0);
      if (t == 0 && j == 0) ws.st[NX_SP_EIG_TICKET] = 0;
      for (int i = t; v && i < n; i += nt)
        M(ws.z, i, j) = elt<T>(float(i == j));
    }
    barrier();
    if (t == 0 && j == 0) {
      ws.ok[1] = e;
      ws.st[NX_SP_EIG_PHASE] = ok ? NX_SP_EIG_BEGIN : NX_SP_EIG_DONE;
      ws.st[NX_SP_EIG_I] = ws.ok[3];
      ws.st[NX_SP_EIG_L] = ws.ok[2];
      ws.st[NX_SP_EIG_ITS] = 0;
      ws.st[NX_SP_EIG_KDEFL] = 0;
    }
    barrier();
  }
}

/* Hessenberg (blocked xGEHRD with xLAHR2's panel) over columns [0, n − 1)
   of every matrix, whatever its [lo, hi]: a column whose elements below
   the subdiagonal are zero, as isolation leaves them outside [lo, hi),
   makes τ = 0, so the reduction changes nothing there. The panel of
   [nbk] columns from [j0] runs as nbk + 1 steps, then its products: with
   Q = I − V T Vᴴ its reflectors' product and Y = H V T,

     H(:, jn:n)      −= Y V(jn:n, :)ᴴ                 jn = j0 + nbk
     H(j0+1:n, jn:n) −= V Tᴴ (Vᴴ H(j0+1:n, jn:n))

   Step i: where i > 0, y = H(:, cp+1:n) v_p for p = i − 1, cp = j0 + p,
   over every row, the panel's columns past cp as the panel found them;
   a unit is a tile of NX_SP_THREADS rows by hd_width columns, which
   writes its partial sums to X. The last unit of a matrix to take its
   ticket then, one group:
     - sums the partials in order of their columns, and finishes
       Y(:, p) = τ_p (y − Y(:, 0:p) Vᴴ v_p) and T's column p;
     - where i < nbk, brings column c = j0 + i up to date, from the
       right by Y and from the left by Qᴴ over the panel's reflectors
       so far, and makes its reflector: v_i into V, β into H(c + 1, c),
       v_i's tail below it.
   At i = 0 a unit a matrix makes the panel's first reflector. Every
   sum runs in one order fixed by n, c and the group's size. */

/* The columns of a unit of a Hessenberg step's product of [len]
   columns: 64 times the 1024s it spans, so at most 16 units a tile of
   rows. */
static inline int hd_width(int len) { return 64 * ((len + 1023) / 1024); }

template <class T>
static inline void eig_hd(grp g, long gx, long ngx, threadgroup uchar *lds,
                          device uchar *wsp, int n, int j0, int nbk, int i,
                          ulong per, long first, long count) {
  threadgroup float *sh = (threadgroup float *)lds;
  threadgroup T *t1 = (threadgroup T *)(lds + NX_SP_TD_T1),
                *t2 = (threadgroup T *)(lds + NX_SP_TD_T2);
  threadgroup uint *flag = (threadgroup uint *)(lds + NX_SP_HD_FLAG);
  const int t = g.tid, nt = g.nthr, lane = t % 32, warp = t / 32,
            nw = nt / 32;
  const int p = i - 1, cp = j0 + p, len = n - cp - 1;
  const int wd = i > 0 ? hd_width(len) : 1;
  const int chunks = i > 0 ? (len + wd - 1) / wd : 0;
  const int tiles = (n + nt - 1) / nt;
  const int units = i > 0 ? tiles * chunks : 1;
  const bool small = is_small(count);
  for (long u = first + gx; u < count; u += ngx) {
    long b = u;
    const int k = int(split(b, units, small));
    const eig_ws<T> ws = eig_of<T>(wsp, b, n, per);
    if (!ws.ok[0]) continue;
    /* Written and read through coherent pointers, so that the fence
       before the ticket makes each part visible to the last unit. */
    coherent(device) device T *part = (coherent(device) device T *)ws.x;
    if (i > 0) {
      long q = k;
      const int r = int(split(q, tiles, true)) * nt + t;
      const int c0 = cp + 1 + int(q) * wd, c1 = metal::min(n, c0 + wd);
      if (r < n) {
        T s = elt<T>(0);
        for (int col = c0; col < c1; col++)
          s += T(M(ws.h, r, col)) * T(M(ws.v, col, p));
        part[ulong(q) * n + r] = s;
      }
    }
    if (!nx_last((device metal::atomic_uint *)&ws.st[NX_SP_EIG_TICKET],
                 uint(units), uint(t), flag))
      continue;
    device T *h = ws.h, *y = ws.y, *v = ws.v, *tt = ws.tt;
    if (i > 0) {
      /* Y(:, p) = τ (y − Y(:, 0:p) u), u = V(:, 0:p)ᴴ v_p; T(0:p, p) =
         −τ T(0:p, 0:p) u, T(p, p) = τ, zeros below. */
      const T tau = ws.tau[cp];
      for (int q = warp; q < p; q += nw) {
        T s = elt<T>(0);
        for (int r = cp + 1 + lane; r < n; r += 32)
          s += conj(T(M(v, r, q))) * T(M(v, r, p));
        s = warp_sum(s);
        if (lane == 0) t1[q] = s;
      }
      barrier();
      for (int r = t; r < n; r += nt) {
        T s = elt<T>(0);
        for (int q = 0; q < chunks; q++) s += T(part[ulong(q) * n + r]);
        for (int q = 0; q < p; q++) s -= T(M(y, r, q)) * T(t1[q]);
        M(y, r, p) = tau * s;
      }
      if (t < NX_SP_TNB) {
        T s = elt<T>(0);
        for (int q = t; q < p; q++) s += T(tt[t + q * NX_SP_TNB]) * T(t1[q]);
        tt[t + p * NX_SP_TNB] =
            t < p ? -(tau * s) : (t == p ? tau : elt<T>(0));
      }
      barrier();
    }
    if (i == nbk) continue;
    const int c = j0 + i;
    if (i > 0) {
      /* Column c from the right: H(:, c) −= Y(:, 0:i) conj(V(c, 0:i))ᵀ. */
      if (t < i) t1[t] = conj(T(M(v, c, t)));
      barrier();
      for (int r = t; r < n; r += nt) {
        T s = M(h, r, c);
        for (int q = 0; q < i; q++) s -= T(M(y, r, q)) * T(t1[q]);
        M(h, r, c) = s;
      }
      barrier();
      /* From the left by Qᴴ = I − V Tᴴ Vᴴ over rows (j0, n): w = Vᴴ a,
         z = Tᴴ w, a −= V z. */
      for (int q = warp; q < i; q += nw) {
        T s = elt<T>(0);
        for (int r = j0 + 1 + q + lane; r < n; r += 32)
          s += conj(T(M(v, r, q))) * T(M(h, r, c));
        s = warp_sum(s);
        if (lane == 0) t2[q] = s;
      }
      barrier();
      if (t < i) {
        T s = elt<T>(0);
        for (int q = 0; q <= t; q++)
          s += conj(T(tt[q + t * NX_SP_TNB])) * T(t2[q]);
        t1[t] = s;
      }
      barrier();
      for (int r = j0 + 1 + t; r < n; r += nt) {
        T s = M(h, r, c);
        for (int q = 0; q < i; q++) s -= T(M(v, r, q)) * T(t1[q]);
        M(h, r, c) = s;
      }
      barrier();
    }
    device T *alpha = &M(h, c + 1, c);
    const T tau = reflector<T>(g, alpha, alpha + 1, n - c - 2, 1, sh);
    for (int r = t; r < n; r += nt)
      M(v, r, i) = r <= c ? elt<T>(0)
                          : (r == c + 1 ? elt<T>(1) : T(M(h, r, c)));
    if (t == 0) ws.tau[c] = tau;
    barrier();
  }
}

/* Vc (row-major (n − j0 − 1) x nbk, in V's place) the reflectors of
   the Hessenberg panel of columns [j0, j0 + nbk) as xORGHR applies them
   to Z = I: reflector c for c in [lo, hi), its unit at row c + 1, its
   rows to hi, zeros elsewhere and for a matrix that is not finite.
   Before H's subdiagonal is cleared. Then G = Vcᴴ Vc runs as a product,
   larft (sp_block.h) and the panel's block reflector's products on Z. A
   thread an element of the matrices' Vc. */
template <class T>
static inline void eig_vcopy(grp g, long gx, long ngx, device uchar *wsp,
                             int n, int j0, int nbk, ulong per, long first,
                             long count) {
  const long els = long(n - j0 - 1) * nbk;
  const bool small = is_small(count);
  for (long x = first + gx * g.nthr + g.tid; x < count; x += ngx * g.nthr) {
    long b = x;
    const int k = int(split(b, els, small));
    const int row = k / nbk;
    const int r = j0 + 1 + row, c = j0 + k - row * nbk;
    const eig_ws<T> ws = eig_of<T>(wsp, b, n, per);
    const int lo = ws.ok[2], hi = ws.ok[3];
    T e = elt<T>(0);
    if (ws.ok[0] && c >= lo && c < hi && r > c && r <= hi)
      e = r == c + 1 ? elt<T>(1) : T(M(ws.h, r, c));
    ws.v[k] = e;
  }
}

/* Whether H's subdiagonal element (k, k − 1) is negligible in the active
   block [lo, hi] (Ahues and Tisseur's test, as xLAHQR). */
template <class T>
static inline bool negligible(device const T *h, int n, int k, int lo, int hi,
                              float smlnum) {
  const float ulp = 2 * lim::eps();
  if (mag1(T(M(h, k, k - 1))) <= smlnum) return true;
  float tst = mag1(T(M(h, k - 1, k - 1))) + mag1(T(M(h, k, k)));
  if (tst == 0) {
    if (k - 2 >= lo) tst += fabs_(re(T(M(h, k - 1, k - 2))));
    if (k + 1 <= hi) tst += fabs_(re(T(M(h, k + 1, k))));
  }
  if (!(fabs_(re(T(M(h, k, k - 1)))) <= ulp * tst)) return false;
  float x = mag1(T(M(h, k, k - 1))), y = mag1(T(M(h, k - 1, k)));
  const float ab = fmax_(x, y), ba = fmin_(x, y);
  x = mag1(T(M(h, k, k)));
  y = mag1(T(M(h, k - 1, k - 1)) - T(M(h, k, k)));
  const float aa = fmax_(x, y), bb = fmin_(x, y), s = aa + ab;
  const float tt = ulp * (bb * (aa / s));
  return ba * (ab / s) <= fmax_(smlnum, tt);
}

/* sqrt of a complex number, principal branch. */
static inline cf csqrt(cf a) {
  const float m = hypot_(a.re, a.im);
  if (m == 0) return C(0, a.im);
  const float r = sqrt_((m + fabs_(a.re)) / 2);
  if (a.re >= 0) return C(r, a.im / (2 * r));
  return C(fabs_(a.im) / (2 * r), copysign_(r, a.im));
}

/* The iteration's state between launches (NX_SP_EIG_*). */
struct qr_state {
  int phase, i, l, its, kdefl;
};

static inline qr_state state_of(device const int *st) {
  qr_state s;
  s.phase = st[NX_SP_EIG_PHASE];
  s.i = st[NX_SP_EIG_I];
  s.l = st[NX_SP_EIG_L];
  s.its = st[NX_SP_EIG_ITS];
  s.kdefl = st[NX_SP_EIG_KDEFL];
  return s;
}

/* H with every element below the subdiagonal 0, the start of the
   iteration. */
template <class T>
static inline void eig_clear(grp g, device T *h, int n) {
  const ulong nn = ulong(n) * n;
  for (ulong k = g.tid; k < nn; k += g.nthr)
    if (int(k % n) > int(k / n) + 1) h[k] = elt<T>(0);
  barrier();
}

/* eig_clear over the matrices' elements from [first] to [count] − 1,
   column-major, a thread each, in each matrix whose iteration has not
   begun: the multishift QR's start, so that no launch of it carries a
   pass over H. */
template <class T>
static inline void eig_clears(grp g, long gx, long ngx, device uchar *wsp,
                              int n, ulong per, long first, long count) {
  const bool small = is_small(count);
  const long nn = long(n) * n;
  for (long q = first + gx * g.nthr + g.tid; q < count; q += ngx * g.nthr) {
    long b = q;
    long e = split(b, nn, small);
    const int i = int(split(e, n, small)), j = int(e);
    const eig_ws<T> ws = eig_of<T>(wsp, b, n, per);
    if (i > j + 1 && ws.st[NX_SP_EIG_PHASE] == NX_SP_EIG_BEGIN)
      M(ws.h, i, j) = elt<T>(0);
  }
}

/* Complex: single-shift QR sweeps (xLAHQR), at most [q] of them from
   the state [s]. H made upper triangular in columns [i1, i2] under
   [wantt], Z's rows [0, n) rotated where [z]. The state becomes FAILED
   where the matrix's sweeps reach [itmax]: xLAHQR's limit, without its
   last step, whose result xLAHQR never tests; or, where [cap] is not
   negative, where this call's sweeps have chased bulges through [cap]
   positions, rows [lo, s.i] then unconverged. H below its subdiagonal
   is cleared first where [clear]. */
static inline void lahqr(grp g, thread qr_state &s, bool wantt, int n, int lo,
                         int hi, device cf *h, device float *wr,
                         device float *wi, device cf *z, int itq, int q,
                         int cap = -1, bool clear = true) {
  const int t = g.tid, nt = g.nthr;
  const float ulp = 2 * lim::eps();
  if (s.phase == NX_SP_EIG_BEGIN) {
    if (clear) eig_clear(g, h, n);
    if (lo == hi) {
      wr[lo] = re(cf(M(h, lo, lo)));
      wi[lo] = im(cf(M(h, lo, lo)));
      s.phase = NX_SP_EIG_DONE;
      return;
    }
    if (t == 0) {
      for (int j = lo; j <= hi - 3; j++)
        M(h, j + 2, j) = M(h, j + 3, j) = C(0, 0);
      if (lo <= hi - 2) M(h, hi, hi - 2) = C(0, 0);
    }
    const int jlo = wantt ? 0 : lo, jhi = wantt ? n - 1 : hi;
    /* The subdiagonal made real by a diagonal similarity. */
    for (int i = lo + 1; i <= hi; i++) {
      barrier();
      const cf x = M(h, i, i - 1);
      if (x.im == 0) continue;
      cf sc = x / mag1(x);
      sc = conj(sc) / lapy3(sc.re, sc.im, 0.0f);
      const float ax = lapy3(x.re, x.im, 0.0f);
      barrier();
      for (int j = i + t; j <= jhi; j += nt) M(h, i, j) = cf(M(h, i, j)) * sc;
      barrier();
      for (int j = jlo + t; j <= metal::min(jhi, i + 1); j += nt)
        M(h, j, i) = cf(M(h, j, i)) * conj(sc);
      for (int j = t; z && j < n; j += nt)
        M(z, j, i) = cf(M(z, j, i)) * conj(sc);
      barrier();
      if (t == 0) M(h, i, i - 1) = C(ax, 0);
    }
    s.phase = NX_SP_EIG_RUN;
  }
  barrier();
  const float smlnum = lim::tiny() * (float(hi - lo + 1) / ulp);
  const int itmax = itq * metal::max(10, hi - lo + 1);
  int i1 = 0, i2 = n - 1;
  int i = s.i, l = s.l, its = s.its, kdefl = s.kdefl, pos = 0;
  for (int sweeps = 0; i >= lo;) {
    barrier();
    int k = i;
    while (k > l && !negligible(h, n, k, lo, hi, smlnum)) k--;
    l = k;
    barrier();
    if (l > lo && t == 0) M(h, l, l - 1) = C(0, 0);
    if (l >= i) {
      barrier();
      if (t == 0) {
        wr[i] = cf(M(h, i, i)).re;
        wi[i] = cf(M(h, i, i)).im;
      }
      /* its runs on: the limit is the matrix's total. */
      kdefl = 0;
      i = l - 1;
      l = lo;
      continue;
    }
    if (its == itmax || (cap >= 0 && pos >= cap)) {
      s.phase = NX_SP_EIG_FAILED;
      break;
    }
    /* The launch ends before a sweep, after the deflations its last
       sweep allows: the next launch resumes here, as one launch would
       go on. */
    if (sweeps == q) break;
    kdefl++;
    if (!wantt) i1 = l, i2 = i;
    cf sh;
    if (kdefl % (2 * KEXSH) == 0)
      sh = C(0.75f * fabs_(cf(M(h, i, i - 1)).re), 0) + cf(M(h, i, i));
    else if (kdefl % KEXSH == 0)
      sh = C(0.75f * fabs_(cf(M(h, l + 1, l)).re), 0) + cf(M(h, l, l));
    else {
      sh = M(h, i, i);
      const cf u = csqrt(cf(M(h, i - 1, i))) * csqrt(cf(M(h, i, i - 1)));
      float su = mag1(u);
      if (su != 0) {
        const cf x = (cf(M(h, i - 1, i - 1)) - sh) / 2.0f;
        const float sx = mag1(x);
        su = fmax_(su, sx);
        cf y = su * csqrt((x / su) * (x / su) + (u / su) * (u / su));
        if (sx > 0) {
          const cf xs = x / sx;
          if (xs.re * y.re + xs.im * y.im < 0) y = -y;
        }
        sh = sh - u * cdiv(u, x + y);
      }
    }
    int m = i - 1;
    cf v0, v1;
    for (;; m--) {
      const cf h11 = M(h, m, m), h22 = M(h, m + 1, m + 1);
      cf h11s = h11 - sh;
      float h21 = cf(M(h, m + 1, m)).re;
      const float ss = mag1(h11s) + fabs_(h21);
      h11s = h11s / ss;
      h21 /= ss;
      v0 = h11s;
      v1 = C(h21, 0);
      if (m == l) break;
      if (fabs_(cf(M(h, m, m - 1)).re) * fabs_(h21) <=
          ulp * (mag1(h11s) * (mag1(h11) + mag1(h22))))
        break;
    }
    for (int k2 = m; k2 < i; k2++) {
      barrier();
      if (k2 > m) v0 = M(h, k2, k2 - 1), v1 = M(h, k2 + 1, k2 - 1);
      /* The 2-vector's reflector, every thread alike. */
      cf t1;
      {
        const float xn = mag(v1);
        float ar = v0.re, ai = v0.im;
        if (xn == 0 && ai == 0)
          t1 = C(0, 0);
        else {
          float beta = ar >= 0 ? -lapy3(ar, ai, xn) : lapy3(ar, ai, xn);
          const float sm = safmin();
          int knt = 0;
          cf vv = v1;
          while (fabs_(beta) < sm && knt < 20) {
            knt++;
            vv = vv * (1 / sm);
            beta *= 1 / sm, ar *= 1 / sm, ai *= 1 / sm;
          }
          if (knt) {
            const float an = lapy3(ar, ai, mag(vv));
            beta = ar >= 0 ? -an : an;
          }
          t1 = C((beta - ar) / beta, -(ai / beta));
          v1 = cdiv(vv, C(ar - beta, ai));
          for (int j = 0; j < knt; j++) beta *= sm;
          v0 = C(beta, 0);
        }
      }
      barrier();
      if (k2 > m && t == 0)
        M(h, k2, k2 - 1) = v0, M(h, k2 + 1, k2 - 1) = C(0, 0);
      const cf v2 = v1;
      const float t2 = (t1 * v2).re;
      for (int j = k2 + t; j <= i2; j += nt) {
        const cf sum = conj(t1) * cf(M(h, k2, j)) + t2 * cf(M(h, k2 + 1, j));
        M(h, k2, j) -= sum;
        M(h, k2 + 1, j) -= sum * v2;
      }
      barrier();
      for (int j = i1 + t; j <= metal::min(k2 + 2, i); j += nt) {
        const cf sum = t1 * cf(M(h, j, k2)) + t2 * cf(M(h, j, k2 + 1));
        M(h, j, k2) -= sum;
        M(h, j, k2 + 1) -= sum * conj(v2);
      }
      for (int j = t; z && j < n; j += nt) {
        const cf sum = t1 * cf(M(z, j, k2)) + t2 * cf(M(z, j, k2 + 1));
        M(z, j, k2) -= sum;
        M(z, j, k2 + 1) -= sum * conj(v2);
      }
      if (k2 == m && m > l) {
        /* H(m + 1, m) made real again, as the sweep started below l. */
        cf x = C(1, 0) - t1;
        x = x / lapy3(x.re, x.im, 0.0f);
        barrier();
        if (t == 0) {
          M(h, m + 1, m) = cf(M(h, m + 1, m)) * conj(x);
          if (m + 2 <= i) M(h, m + 2, m + 1) = cf(M(h, m + 2, m + 1)) * x;
        }
        for (int j = m; j <= i; j++) {
          if (j == m + 1) continue;
          barrier();
          for (int p = j + 1 + t; p <= i2; p += nt)
            M(h, j, p) = cf(M(h, j, p)) * x;
          barrier();
          for (int p = i1 + t; p < j; p += nt)
            M(h, p, j) = cf(M(h, p, j)) * conj(x);
          for (int p = t; z && p < n; p += nt)
            M(z, p, j) = cf(M(z, p, j)) * conj(x);
        }
      }
    }
    barrier();
    cf x = M(h, i, i - 1);
    if (x.im != 0) {
      const float r = lapy3(x.re, x.im, 0.0f);
      x = x / r;
      barrier();
      if (t == 0) M(h, i, i - 1) = C(r, 0);
      for (int p = i + 1 + t; p <= i2; p += nt)
        M(h, i, p) = cf(M(h, i, p)) * conj(x);
      barrier();
      for (int p = i1 + t; p < i; p += nt) M(h, p, i) = cf(M(h, p, i)) * x;
      for (int p = t; z && p < n; p += nt) M(z, p, i) = cf(M(z, p, i)) * x;
    }
    its++;
    sweeps++;
    pos += i - m;
  }
  if (s.phase == NX_SP_EIG_RUN && i < lo) s.phase = NX_SP_EIG_DONE;
  s.i = i, s.l = l, s.its = its, s.kdefl = kdefl;
}

/* The Schur factorisation of the real 2 x 2 [a b; c d] (xLANV2). */
static inline void lanv2(thread float &a, thread float &b, thread float &c,
                         thread float &d, thread float &rt1r,
                         thread float &rt1i, thread float &rt2r,
                         thread float &rt2i, thread float &cs,
                         thread float &sn) {
  const float ulp = 2 * lim::eps();
  const float safmn2 = 0x1p-51f, safmx2 = 1 / safmn2;
  if (c == 0) {
    cs = 1;
    sn = 0;
  } else if (b == 0) {
    cs = 0;
    sn = 1;
    const float tt = d;
    d = a;
    a = tt;
    b = -c;
    c = 0;
  } else if (a - d == 0 && copysign_(1.0f, b) != copysign_(1.0f, c)) {
    cs = 1;
    sn = 0;
  } else {
    float temp = a - d, p = temp / 2;
    const float bcmax = fmax_(fabs_(b), fabs_(c));
    const float bcmis =
        fmin_(fabs_(b), fabs_(c)) * copysign_(1.0f, b) * copysign_(1.0f, c);
    const float scale = fmax_(fabs_(p), bcmax);
    float zz = (p / scale) * p + (bcmax / scale) * bcmis;
    if (zz >= 4 * ulp) {
      zz = p + copysign_(sqrt_(scale) * sqrt_(zz), p);
      a = d + zz;
      d = d - (bcmax / zz) * bcmis;
      const float tau = lapy3(c, zz, 0.0f);
      cs = zz / tau;
      sn = c / tau;
      b = b - c;
      c = 0;
    } else {
      float sigma = b + c;
      for (int count = 1;; count++) {
        const float sc = fmax_(fabs_(temp), fabs_(sigma));
        if (sc >= safmx2) {
          sigma *= safmn2;
          temp *= safmn2;
          if (count <= 20) continue;
        }
        if (sc <= safmn2) {
          sigma *= safmx2;
          temp *= safmx2;
          if (count <= 20) continue;
        }
        break;
      }
      p = temp / 2;
      float tau = lapy3(sigma, temp, 0.0f);
      cs = sqrt_((1 + fabs_(sigma) / tau) / 2);
      sn = -(p / (tau * cs)) * copysign_(1.0f, sigma);
      const float aa = a * cs + b * sn, bb = -a * sn + b * cs;
      const float cc = c * cs + d * sn, dd = -c * sn + d * cs;
      a = aa * cs + cc * sn;
      b = bb * cs + dd * sn;
      c = -aa * sn + cc * cs;
      d = -bb * sn + dd * cs;
      temp = (a + d) / 2;
      a = d = temp;
      if (c != 0 && b == 0) {
        b = -c;
        c = 0;
        temp = cs;
        cs = -sn;
        sn = temp;
      } else if (c != 0 && copysign_(1.0f, b) == copysign_(1.0f, c)) {
        const float sab = sqrt_(fabs_(b)), sac = sqrt_(fabs_(c));
        p = copysign_(sab * sac, c);
        tau = 1 / sqrt_(fabs_(b + c));
        a = temp + p;
        d = temp - p;
        b = b - c;
        c = 0;
        const float cs1 = sab * tau, sn1 = sac * tau;
        temp = cs * cs1 - sn * sn1;
        sn = cs * sn1 + sn * cs1;
        cs = temp;
      }
    }
  }
  rt1r = a;
  rt2r = d;
  rt1i = c == 0 ? 0 : sqrt_(fabs_(b)) * sqrt_(fabs_(c));
  rt2i = -rt1i;
}

/* Real: Francis double-shift QR sweeps (xLAHQR), each complex pair a
   2 x 2 block in xLANV2's form under [wantt], at most [q] of them from
   the state [s]. The state becomes FAILED as the complex one's does. */
static inline void lahqr(grp g, thread qr_state &s, bool wantt, int n, int lo,
                         int hi, device float *h, device float *wr,
                         device float *wi, device float *z, int itq, int q,
                         int cap = -1, bool clear = true) {
  const int t = g.tid, nt = g.nthr;
  const float ulp = 2 * lim::eps();
  if (s.phase == NX_SP_EIG_BEGIN) {
    if (clear) eig_clear(g, h, n);
    if (lo == hi) {
      if (t == 0) wr[lo] = M(h, lo, lo), wi[lo] = 0;
      s.phase = NX_SP_EIG_DONE;
      return;
    }
    if (t == 0) {
      for (int j = lo; j <= hi - 3; j++) M(h, j + 2, j) = M(h, j + 3, j) = 0;
      if (lo <= hi - 2) M(h, hi, hi - 2) = 0;
    }
    s.phase = NX_SP_EIG_RUN;
  }
  const float smlnum = lim::tiny() * (float(hi - lo + 1) / ulp);
  const int itmax = itq * metal::max(10, hi - lo + 1);
  int i1 = 0, i2 = n - 1;
  int i = s.i, l = s.l, its = s.its, kdefl = s.kdefl, pos = 0;
  for (int sweeps = 0; i >= lo;) {
    barrier();
    int k = i;
    while (k > l && !negligible(h, n, k, lo, hi, smlnum)) k--;
    l = k;
    barrier();
    if (l > lo && t == 0) M(h, l, l - 1) = 0;
    if (l >= i - 1) {
      barrier();
      if (l == i) {
        if (t == 0) wr[i] = M(h, i, i), wi[i] = 0;
      } else {
        float a = M(h, i - 1, i - 1), b = M(h, i - 1, i), c = M(h, i, i - 1),
              d = M(h, i, i), r1r, r1i, r2r, r2i, cs, sn;
        lanv2(a, b, c, d, r1r, r1i, r2r, r2i, cs, sn);
        barrier();
        if (t == 0) {
          M(h, i - 1, i - 1) = a, M(h, i - 1, i) = b, M(h, i, i - 1) = c,
                       M(h, i, i) = d;
          wr[i - 1] = r1r, wi[i - 1] = r1i, wr[i] = r2r, wi[i] = r2i;
        }
        if (wantt) {
          for (int j = i + 1 + t; j <= i2; j += nt) {
            const float x = M(h, i - 1, j), y = M(h, i, j);
            M(h, i - 1, j) = cs * x + sn * y;
            M(h, i, j) = cs * y - sn * x;
          }
          for (int j = i1 + t; j < i - 1; j += nt) {
            const float x = M(h, j, i - 1), y = M(h, j, i);
            M(h, j, i - 1) = cs * x + sn * y;
            M(h, j, i) = cs * y - sn * x;
          }
        }
        for (int j = t; z && j < n; j += nt) {
          const float x = M(z, j, i - 1), y = M(z, j, i);
          M(z, j, i - 1) = cs * x + sn * y;
          M(z, j, i) = cs * y - sn * x;
        }
      }
      /* its runs on: the limit is the matrix's total. */
      kdefl = 0;
      i = l - 1;
      l = lo;
      continue;
    }
    if (its == itmax || (cap >= 0 && pos >= cap)) {
      s.phase = NX_SP_EIG_FAILED;
      break;
    }
    /* The launch ends before a sweep, after the deflations its last
       sweep allows: the next launch resumes here, as one launch would
       go on. */
    if (sweeps == q) break;
    kdefl++;
    if (!wantt) i1 = l, i2 = i;
    float h11, h12, h21, h22, sh;
    if (kdefl % (2 * KEXSH) == 0 || kdefl % KEXSH == 0) {
      const int p = kdefl % (2 * KEXSH) == 0 ? i : l;
      sh = kdefl % (2 * KEXSH) == 0
               ? fabs_(M(h, i, i - 1)) + fabs_(M(h, i - 1, i - 2))
               : fabs_(M(h, l + 1, l)) + fabs_(M(h, l + 2, l + 1));
      h11 = h22 = 0.75f * sh + M(h, p, p);
      h12 = -0.4375f * sh;
      h21 = sh;
    } else {
      h11 = M(h, i - 1, i - 1);
      h21 = M(h, i, i - 1);
      h12 = M(h, i - 1, i);
      h22 = M(h, i, i);
    }
    sh = fabs_(h11) + fabs_(h12) + fabs_(h21) + fabs_(h22);
    float rt1r = 0, rt1i = 0, rt2r = 0, rt2i = 0;
    if (sh != 0) {
      h11 /= sh, h21 /= sh, h12 /= sh, h22 /= sh;
      const float tr = (h11 + h22) / 2,
                  det = (h11 - tr) * (h22 - tr) - h12 * h21;
      const float rtdisc = sqrt_(fabs_(det));
      if (det >= 0) {
        rt1r = rt2r = tr * sh;
        rt1i = rtdisc * sh;
        rt2i = -rt1i;
      } else {
        rt1r = tr + rtdisc;
        rt2r = tr - rtdisc;
        rt1r = rt2r =
            (fabs_(rt1r - h22) <= fabs_(rt2r - h22) ? rt1r : rt2r) * sh;
      }
    }
    int m = i - 2;
    float v0, v1, v2;
    for (;; m--) {
      float h21s = M(h, m + 1, m);
      const float hmm = M(h, m, m);
      sh = fabs_(hmm - rt2r) + fabs_(rt2i) + fabs_(h21s);
      h21s = M(h, m + 1, m) / sh;
      v0 = h21s * M(h, m, m + 1) + (hmm - rt1r) * ((hmm - rt2r) / sh) -
           rt1i * (rt2i / sh);
      v1 = h21s * (hmm + M(h, m + 1, m + 1) - rt1r - rt2r);
      v2 = h21s * M(h, m + 2, m + 1);
      sh = fabs_(v0) + fabs_(v1) + fabs_(v2);
      v0 /= sh, v1 /= sh, v2 /= sh;
      if (m == l) break;
      if (fabs_(M(h, m, m - 1)) * (fabs_(v1) + fabs_(v2)) <=
          ulp * fabs_(v0) *
              (fabs_(M(h, m - 1, m - 1)) + fabs_(hmm) +
               fabs_(M(h, m + 1, m + 1))))
        break;
    }
    for (int k2 = m; k2 < i; k2++) {
      barrier();
      const int nr = metal::min(3, i - k2 + 1);
      if (k2 > m) {
        v0 = M(h, k2, k2 - 1);
        v1 = M(h, k2 + 1, k2 - 1);
        if (nr == 3) v2 = M(h, k2 + 2, k2 - 1);
      }
      /* The reflector of [v0; v1; v2], every thread alike. */
      float t1 = 0;
      {
        const float xn = nr == 3 ? lapy3(v1, v2, 0.0f) : fabs_(v1);
        float ar = v0;
        if (xn != 0) {
          const float sm = safmin();
          float beta = ar >= 0 ? -lapy3(ar, 0.0f, xn) : lapy3(ar, 0.0f, xn);
          int knt = 0;
          float x1 = v1, x2 = nr == 3 ? v2 : 0;
          while (fabs_(beta) < sm && knt < 20) {
            knt++;
            x1 *= 1 / sm, x2 *= 1 / sm, beta *= 1 / sm, ar *= 1 / sm;
          }
          if (knt) {
            const float an = lapy3(ar, 0.0f, lapy3(x1, x2, 0.0f));
            beta = ar >= 0 ? -an : an;
          }
          t1 = (beta - ar) / beta;
          v1 = x1 / (ar - beta);
          if (nr == 3) v2 = x2 / (ar - beta);
          for (int j = 0; j < knt; j++) beta *= sm;
          v0 = beta;
        }
      }
      barrier();
      if (t == 0) {
        if (k2 > m) {
          M(h, k2, k2 - 1) = v0;
          M(h, k2 + 1, k2 - 1) = 0;
          if (k2 < i - 1) M(h, k2 + 2, k2 - 1) = 0;
        } else if (m > l)
          M(h, k2, k2 - 1) *= 1 - t1;
      }
      const float u2 = v1, t2 = t1 * u2, u3 = nr == 3 ? v2 : 0, t3 = t1 * u3;
      for (int j = k2 + t; j <= i2; j += nt) {
        const float sum = M(h, k2, j) + u2 * M(h, k2 + 1, j) +
                          (nr == 3 ? u3 * M(h, k2 + 2, j) : 0.0f);
        M(h, k2, j) -= sum * t1;
        M(h, k2 + 1, j) -= sum * t2;
        if (nr == 3) M(h, k2 + 2, j) -= sum * t3;
      }
      barrier();
      const int e = nr == 3 ? metal::min(k2 + 3, i) : i;
      for (int j = i1 + t; j <= e; j += nt) {
        const float sum = M(h, j, k2) + u2 * M(h, j, k2 + 1) +
                          (nr == 3 ? u3 * M(h, j, k2 + 2) : 0.0f);
        M(h, j, k2) -= sum * t1;
        M(h, j, k2 + 1) -= sum * t2;
        if (nr == 3) M(h, j, k2 + 2) -= sum * t3;
      }
      for (int j = t; z && j < n; j += nt) {
        const float sum = M(z, j, k2) + u2 * M(z, j, k2 + 1) +
                          (nr == 3 ? u3 * M(z, j, k2 + 2) : 0.0f);
        M(z, j, k2) -= sum * t1;
        M(z, j, k2 + 1) -= sum * t2;
        if (nr == 3) M(z, j, k2 + 2) -= sum * t3;
      }
    }
    its++;
    sweeps++;
    pos += i - m;
  }
  if (s.phase == NX_SP_EIG_RUN && i < lo) s.phase = NX_SP_EIG_DONE;
  s.i = i, s.l = l, s.its = its, s.kdefl = kdefl;
}

/* The multishift QR with early deflation (xLAQR0, its window's
   deflation xLAQR3 and its sweep of small bulges xLAQR5) on a matrix
   whose active block passes MS_NMIN rows; a block of MS_NMIN rows or
   less is finished by the double-shift QR (lahqr above), as xHSEQR
   does. Indices are LAPACK's, from 1, through E1.

   An iteration takes an early deflation (AED) on the window of at most
   MS_NWMAX rows at the active block's foot: the window's Schur form by
   lahqr, its eigenvalues whose spike element is negligible deflated,
   the others moved to its top, then the spike reflected back and the
   window reduced to Hessenberg form again. Where it deflates little,
   a sweep follows: ns shifts, ns/2 bulges of 3 rows chased down the
   block in windows of 2 ns rows, each window's reflectors accumulated
   in U, whose product then updates the rows above the window, the
   columns to its right and Z.

   Each update outside a window, U's or an early deflation's V, is the
   one product ms_dot, an output's terms in ascending order. The group
   applies the updates near the launch's windows: Uᴴ on a window's rows
   up to the last column the launch's windows touch, U on the rows from
   its first window's top, and an early deflation's V on the 16 rows
   above its window, which the next sweep's shifts read. It logs the
   rest (ms_log), which eig_drain applies over the GPU before the next
   launch: an element's factors reach it in the same order and through
   the same ms_dot either way, and no element takes both a left factor
   by a column and a right one by a row in one drain, so the bits are
   the group's alone.

   The state between launches is in the iteration's words. A launch
   spends an allowance (ms_allowance): it stops before a unit that would
   pass it, at its cap of windows or a full log, after an early
   deflation, whose rows above the next units read, and at a sweep's
   end. Each update is complete when its drain ends, so where a launch
   ends changes no bit. */

#define MS_NSR 16
#define MS_NWR 16
#define MS_NWMAX 32
#define MS_NIBBLE 14
#define MS_KEXNW 5
#define MS_KEXSH 6

#define E1(x, ld, i, j) (x)[(ulong)((i) - 1) + (ulong)((j) - 1) * (ulong)(ld)]

/* The scratch of a matrix's iteration, in the Hessenberg panel's Y, V
   and T, which are free once Z is formed: U, KDU x KDU; the shifts'
   copy, NS x NS; two vectors of 32; the window T and its V, jw x jw. */
template <class T> struct ms_ws {
  device T *u, *sc, *w1, *w2, *tw, *vw;
};

template <class T> static inline ms_ws<T> ms_of(thread const eig_ws<T> &ws) {
  ms_ws<T> m;
  m.u = ws.y;
  m.sc = ws.y + MS_KDU * MS_KDU;
  m.w1 = m.sc + MS_NSR * MS_NSR;
  m.w2 = m.w1 + MS_NWMAX;
  m.tw = ws.v;
  m.vw = ws.tt;
  return m;
}

/* The log of a launch's far updates, in the scratch, which the QR
   leaves free: MS_LOGN entries of MS_LOGW words, then their factors,
   [cap] elements. An entry: the factor's order nu, its first row (as a
   left factor) or column (as a right one) f, the columns [l0, l1] its
   left factor takes, the rows [r0, r1) its right factor takes, whether
   Z's rows take it, and its offset in the factors, which hold it nu x nu
   column-major. eig_qr empties it as a launch starts, and eig_drain
   applies it in order. */
template <class T> struct ms_log {
  device int *hd;
  device T *fs;
  long cap;
};

template <class T>
static inline ms_log<T> ms_log_of(thread const eig_ws<T> &ws, int n) {
  ms_log<T> l;
  l.hd = (device int *)ws.s;
  l.fs = (device T *)(l.hd + MS_LOGN * MS_LOGW);
  l.cap = eig_log_cap(n, sizeof(T));
  return l;
}

/* Appends to [lg] the nu x nu factor at [u], its columns [us] apart, and
   its bounds: every thread copies, thread 0 writes the entry. */
template <class T>
static inline void ms_append(grp g, thread const ms_log<T> &lg,
                             thread int &entries, thread long &used,
                             device const T *u, int us, int nu, int f, int l0,
                             int l1, int r0, int r1, bool z) {
  device T *dst = lg.fs + used;
  for (int p = g.tid; p < nu * nu; p += g.nthr)
    dst[p] = u[p % nu + (p / nu) * us];
  if (g.tid == 0) {
    device int *e = lg.hd + entries * MS_LOGW;
    e[0] = nu, e[1] = f, e[2] = l0, e[3] = l1, e[4] = r0, e[5] = r1;
    e[6] = int(z), e[7] = int(used);
  }
  entries++;
  used += long(nu) * nu;
}

/* A reflector of order 2 or 3 (xLARFG), every thread alike: [a; x1; x2]
   into [β; 0; 0], [x1; x2] becoming v's tail and a β. Returns τ. */
template <class T>
static inline T larfg3(int nr, thread T &a, thread T &x1, thread T &x2) {
  const float xn = nr == 3 ? lapy3(mag(x1), mag(x2), 0.0f) : mag(x1);
  float ar = re(a), ai = im(a);
  if (xn == 0 && ai == 0) return elt<T>(0);
  const float sm = safmin();
  float beta = ar >= 0 ? -lapy3(ar, ai, xn) : lapy3(ar, ai, xn);
  int knt = 0;
  T y1 = x1, y2 = x2;
  while (fabs_(beta) < sm && knt < 20) {
    knt++;
    y1 = y1 * (1 / sm);
    y2 = y2 * (1 / sm);
    beta *= 1 / sm, ar *= 1 / sm, ai *= 1 / sm;
  }
  if (knt) {
    const float xk = nr == 3 ? lapy3(mag(y1), mag(y2), 0.0f) : mag(y1);
    const float an = lapy3(ar, ai, xk);
    beta = ar >= 0 ? -an : an;
  }
  const T tau = elt<T>((beta - ar) / beta, -(ai / beta));
  const T d = elt<T>(ar - beta, ai);
  x1 = cdiv(y1, d);
  if (nr == 3) x2 = cdiv(y2, d);
  for (int j = 0; j < knt; j++) beta *= sm;
  a = elt<T>(beta);
  return tau;
}

/* A multiple of the first column of (H − s1)(H − s2) for H's block of
   order [nr], 2 or 3, from (k, k) (xLAQR1). */
static inline void laqr1(device const float *h, int n, int k, int nr, cf s1,
                         cf s2, thread float *v) {
  const float sr1 = s1.re, si1 = s1.im, sr2 = s2.re, si2 = s2.im;
  const float h11 = E1(h, n, k, k), h21 = E1(h, n, k + 1, k),
              h12 = E1(h, n, k, k + 1), h22 = E1(h, n, k + 1, k + 1);
  if (nr == 2) {
    const float s = fabs_(h11 - sr2) + fabs_(si2) + fabs_(h21);
    if (s == 0) {
      v[0] = v[1] = 0;
      return;
    }
    const float h21s = h21 / s;
    v[0] = h21s * h12 + (h11 - sr1) * ((h11 - sr2) / s) - si1 * (si2 / s);
    v[1] = h21s * (h11 + h22 - sr1 - sr2);
    return;
  }
  const float h31 = E1(h, n, k + 2, k), h13 = E1(h, n, k, k + 2),
              h23 = E1(h, n, k + 1, k + 2), h32 = E1(h, n, k + 2, k + 1),
              h33 = E1(h, n, k + 2, k + 2);
  const float s = fabs_(h11 - sr2) + fabs_(si2) + fabs_(h21) + fabs_(h31);
  if (s == 0) {
    v[0] = v[1] = v[2] = 0;
    return;
  }
  const float h21s = h21 / s, h31s = h31 / s;
  v[0] = (h11 - sr1) * ((h11 - sr2) / s) - si1 * (si2 / s) + h12 * h21s +
         h13 * h31s;
  v[1] = h21s * (h11 + h22 - sr1 - sr2) + h23 * h31s;
  v[2] = h31s * (h11 + h33 - sr1 - sr2) + h21s * h32;
}

static inline void laqr1(device const cf *h, int n, int k, int nr, cf s1,
                         cf s2, thread cf *v) {
  const cf h11 = E1(h, n, k, k), h21 = E1(h, n, k + 1, k),
           h12 = E1(h, n, k, k + 1), h22 = E1(h, n, k + 1, k + 1);
  if (nr == 2) {
    const float s = mag1(h11 - s2) + mag1(h21);
    if (s == 0) {
      v[0] = v[1] = C(0, 0);
      return;
    }
    const cf h21s = h21 / s;
    v[0] = h21s * h12 + (h11 - s1) * ((h11 - s2) / s);
    v[1] = h21s * (h11 + h22 - s1 - s2);
    return;
  }
  const cf h31 = E1(h, n, k + 2, k), h13 = E1(h, n, k, k + 2),
           h23 = E1(h, n, k + 1, k + 2), h32 = E1(h, n, k + 2, k + 1),
           h33 = E1(h, n, k + 2, k + 2);
  const float s = mag1(h11 - s2) + mag1(h21) + mag1(h31);
  if (s == 0) {
    v[0] = v[1] = v[2] = C(0, 0);
    return;
  }
  const cf h21s = h21 / s, h31s = h31 / s;
  v[0] = (h11 - s1) * ((h11 - s2) / s) + h12 * h21s + h13 * h31s;
  v[1] = h21s * (h11 + h22 - s1 - s2) + h23 * h31s;
  v[2] = h31s * (h11 + h33 - s1 - s2) + h21s * h32;
}

/* Whether a sweep's subdiagonal H(k + 1, k) is negligible (xLAQR5's
   test, Ahues and Tisseur's). */
template <class T>
static inline bool ms_tiny(device const T *h, int n, int k, int ktop,
                           int kbot, float smlnum, float ulp) {
  const float hk = mag1(T(E1(h, n, k + 1, k)));
  if (hk == 0) return false;
  float tst1 = mag1(T(E1(h, n, k, k))) + mag1(T(E1(h, n, k + 1, k + 1)));
  if (tst1 == 0) {
    if (k >= ktop + 1) tst1 += mag1(T(E1(h, n, k, k - 1)));
    if (k >= ktop + 2) tst1 += mag1(T(E1(h, n, k, k - 2)));
    if (k >= ktop + 3) tst1 += mag1(T(E1(h, n, k, k - 3)));
    if (k <= kbot - 2) tst1 += mag1(T(E1(h, n, k + 2, k + 1)));
    if (k <= kbot - 3) tst1 += mag1(T(E1(h, n, k + 3, k + 1)));
    if (k <= kbot - 4) tst1 += mag1(T(E1(h, n, k + 4, k + 1)));
  }
  if (!(hk <= fmax_(smlnum, ulp * tst1))) return false;
  const float x = mag1(T(E1(h, n, k, k + 1)));
  const float h12 = fmax_(hk, x), h21 = fmin_(hk, x);
  const float d = mag1(T(E1(h, n, k, k)) - T(E1(h, n, k + 1, k + 1)));
  const float y = mag1(T(E1(h, n, k + 1, k + 1)));
  const float h11 = fmax_(y, d), h22 = fmin_(y, d);
  const float scl = h11 + h12, tst2 = h22 * (h11 / scl);
  return tst2 == 0 || h21 * (h12 / scl) <= fmax_(smlnum, ulp * tst2);
}

/* The shifts' value [i] (from 1 in wr and wi's [k0 − 1]) as a complex
   number. */
static inline cf ms_shift(device const float *wr, device const float *wi,
                          int i) {
  return C(wr[i - 1], wi[i - 1]);
}

/* One window of a sweep (xLAQR5's INCOL step, its reflectors
   accumulated): the chain of ns / 2 bulges of shifts [ks, ks + ns) moved
   down 2 · (ns / 2) rows from column [incol], H's entries in the window
   [max(ktop, incol), min(incol + kdu, kbot)] by the reflectors, the
   others and Z by U: the group's columns before [ce] and rows from [r0],
   the launch's band, and [lg]'s the rest. [v] keeps each bulge's
   reflector from one window to the next: τ, then v's tail. */
template <class T>
static inline void ms_window(grp g, bool wantt, bool wantz, int n, int ktop,
                             int kbot, int ns, int incol, device T *h,
                             device T *z, device const float *wr,
                             device const float *wi, int ks, device T *u,
                             thread T *vt, thread T *va, thread T *vb, int ce,
                             int r0, thread const ms_log<T> &lg,
                             thread int &entries, thread long &used) {
  const int t = g.tid, nt = g.nthr;
  const float ulp = 2 * lim::eps(), smlnum = lim::tiny() * (float(n) / ulp);
  const int nbmps = ns / 2, kdu = 4 * nbmps, ndcol = incol + kdu;
  const int jtop = metal::max(ktop, incol);
  const int jbot = metal::min(ndcol, kbot);
  barrier();
  for (int p = t; p < MS_KDU * MS_KDU; p += nt)
    u[p] = elt<T>(p % MS_KDU == p / MS_KDU ? 1 : 0);
  const int kend = metal::min(incol + 2 * nbmps - 1, kbot - 2);
  for (int krcol = incol; krcol <= kend; krcol++) {
    const int mtop = metal::max(1, (ktop - krcol) / 2 + 1);
    const int mbot = metal::min(nbmps, (kbot - krcol - 1) / 2);
    const int m22 = mbot + 1;
    const bool bmp22 =
        mbot < nbmps && krcol + 2 * (m22 - 1) == kbot - 2;
    if (bmp22) {
      const int k = krcol + 2 * (m22 - 1);
      barrier();
      T a, x1, x2 = elt<T>(0);
      if (k == ktop - 1) {
        T w[3];
        laqr1(h, n, k + 1, 2, ms_shift(wr, wi, ks + 2 * m22 - 2),
              ms_shift(wr, wi, ks + 2 * m22 - 1), w);
        a = w[0], x1 = w[1];
        vt[m22 - 1] = larfg3(2, a, x1, x2);
      } else {
        a = E1(h, n, k + 1, k), x1 = E1(h, n, k + 2, k);
        vt[m22 - 1] = larfg3(2, a, x1, x2);
        barrier();
        if (t == 0) E1(h, n, k + 1, k) = a, E1(h, n, k + 2, k) = elt<T>(0);
      }
      va[m22 - 1] = x1;
      vb[m22 - 1] = elt<T>(0);
      const T t1 = vt[m22 - 1], t2 = t1 * conj(x1);
      barrier();
      for (int j = jtop + t; j <= metal::min(kbot, k + 3); j += nt) {
        const T r = T(E1(h, n, j, k + 1)) + x1 * T(E1(h, n, j, k + 2));
        E1(h, n, j, k + 1) = T(E1(h, n, j, k + 1)) - r * t1;
        E1(h, n, j, k + 2) = T(E1(h, n, j, k + 2)) - r * t2;
      }
      barrier();
      const T l1 = conj(vt[m22 - 1]), l2 = l1 * x1;
      for (int j = k + 1 + t; j <= jbot; j += nt) {
        const T r = T(E1(h, n, k + 1, j)) + conj(x1) * T(E1(h, n, k + 2, j));
        E1(h, n, k + 1, j) = T(E1(h, n, k + 1, j)) - r * l1;
        E1(h, n, k + 2, j) = T(E1(h, n, k + 2, j)) - r * l2;
      }
      barrier();
      const bool tiny = k >= ktop && ms_tiny(h, n, k, ktop, kbot, smlnum, ulp);
      barrier();
      if (tiny && t == 0) E1(h, n, k + 1, k) = elt<T>(0);
      const int kms = k - incol, lo = metal::max(1, ktop - incol);
      for (int j = 1 + t; j <= kdu; j += nt) {
        if (j < lo) continue;
        const T r = T(E1(u, MS_KDU, j, kms + 1)) +
                    x1 * T(E1(u, MS_KDU, j, kms + 2));
        E1(u, MS_KDU, j, kms + 1) = T(E1(u, MS_KDU, j, kms + 1)) - r * t1;
        E1(u, MS_KDU, j, kms + 2) = T(E1(u, MS_KDU, j, kms + 2)) - r * t2;
      }
    }
    for (int m = mbot; m >= mtop; m--) {
      const int k = krcol + 2 * (m - 1);
      barrier();
      T tau, a, x1, x2;
      if (k == ktop - 1) {
        T w[3];
        laqr1(h, n, ktop, 3, ms_shift(wr, wi, ks + 2 * m - 2),
              ms_shift(wr, wi, ks + 2 * m - 1), w);
        a = w[0], x1 = w[1], x2 = w[2];
        tau = larfg3(3, a, x1, x2);
      } else {
        /* The bulge's last row, which the previous window's reflector
           brings in, then its new reflector. */
        const T p1 = vt[m - 1], p2 = p1 * conj(va[m - 1]),
                p3 = p1 * conj(vb[m - 1]);
        const T r = vb[m - 1] * T(E1(h, n, k + 3, k + 2));
        const T h30 = -r * p1, h31 = -r * p2,
                h32 = T(E1(h, n, k + 3, k + 2)) - r * p3;
        barrier();
        if (t == 0)
          E1(h, n, k + 3, k) = h30, E1(h, n, k + 3, k + 1) = h31,
                       E1(h, n, k + 3, k + 2) = h32;
        barrier();
        a = E1(h, n, k + 1, k), x1 = E1(h, n, k + 2, k), x2 = h30;
        tau = larfg3(3, a, x1, x2);
        if (h30 == elt<T>(0) && h31 == elt<T>(0) && !(h32 == elt<T>(0))) {
          /* The bulge collapsed: a fresh one from the shifts, kept where
             it leaves H(k + 2, k) and H(k + 3, k) negligible. */
          T w[3];
          laqr1(h, n, k + 1, 3, ms_shift(wr, wi, ks + 2 * m - 2),
                ms_shift(wr, wi, ks + 2 * m - 1), w);
          T fa = w[0], f1 = w[1], f2 = w[2];
          const T ft = larfg3(3, fa, f1, f2);
          const T q1 = conj(ft), q2 = q1 * f1, q3 = q1 * f2;
          const T rs = T(E1(h, n, k + 1, k)) + conj(f1) * T(E1(h, n, k + 2, k));
          if (!(mag1(T(E1(h, n, k + 2, k)) - rs * q2) + mag1(rs * q3) >
                ulp * (mag1(T(E1(h, n, k, k))) +
                       mag1(T(E1(h, n, k + 1, k + 1))) +
                       mag1(T(E1(h, n, k + 2, k + 2)))))) {
            a = T(E1(h, n, k + 1, k)) - rs * q1;
            tau = ft, x1 = f1, x2 = f2;
          }
        }
        barrier();
        if (t == 0)
          E1(h, n, k + 1, k) = a, E1(h, n, k + 2, k) = elt<T>(0),
                       E1(h, n, k + 3, k) = elt<T>(0);
      }
      vt[m - 1] = tau, va[m - 1] = x1, vb[m - 1] = x2;
      const T t1 = tau, t2 = t1 * conj(x1), t3 = t1 * conj(x2);
      barrier();
      for (int j = jtop + t; j <= metal::min(kbot, k + 3); j += nt) {
        const T r = T(E1(h, n, j, k + 1)) + x1 * T(E1(h, n, j, k + 2)) +
                    x2 * T(E1(h, n, j, k + 3));
        E1(h, n, j, k + 1) = T(E1(h, n, j, k + 1)) - r * t1;
        E1(h, n, j, k + 2) = T(E1(h, n, j, k + 2)) - r * t2;
        E1(h, n, j, k + 3) = T(E1(h, n, j, k + 3)) - r * t3;
      }
      barrier();
      if (t == 0) {
        const T l1 = conj(tau), l2 = l1 * x1, l3 = l1 * x2;
        const T r = T(E1(h, n, k + 1, k + 1)) +
                    conj(x1) * T(E1(h, n, k + 2, k + 1)) +
                    conj(x2) * T(E1(h, n, k + 3, k + 1));
        E1(h, n, k + 1, k + 1) = T(E1(h, n, k + 1, k + 1)) - r * l1;
        E1(h, n, k + 2, k + 1) = T(E1(h, n, k + 2, k + 1)) - r * l2;
        E1(h, n, k + 3, k + 1) = T(E1(h, n, k + 3, k + 1)) - r * l3;
      }
      if (k < ktop) continue;
      barrier();
      const bool tiny = ms_tiny(h, n, k, ktop, kbot, smlnum, ulp);
      barrier();
      if (tiny && t == 0) E1(h, n, k + 1, k) = elt<T>(0);
    }
    /* The bulges' reflectors from the left on the window's columns, each
       column through every bulge in order. */
    barrier();
    const int jlo = metal::max(ktop, krcol + 2 * mtop);
    for (int j = jlo + t; j <= jbot; j += nt)
      for (int m = mbot; m >= mtop; m--) {
        const int k = krcol + 2 * (m - 1);
        if (j < metal::max(ktop, krcol + 2 * m)) continue;
        const T l1 = conj(vt[m - 1]), l2 = l1 * va[m - 1],
                l3 = l1 * vb[m - 1];
        const T r = T(E1(h, n, k + 1, j)) +
                    conj(va[m - 1]) * T(E1(h, n, k + 2, j)) +
                    conj(vb[m - 1]) * T(E1(h, n, k + 3, j));
        E1(h, n, k + 1, j) = T(E1(h, n, k + 1, j)) - r * l1;
        E1(h, n, k + 2, j) = T(E1(h, n, k + 2, j)) - r * l2;
        E1(h, n, k + 3, j) = T(E1(h, n, k + 3, j)) - r * l3;
      }
    /* U's rows, each owned by one thread through the window. */
    const int i4 = metal::min(kdu, krcol + 2 * (mbot - 1) - incol + 5);
    for (int j = 1 + t; j <= kdu; j += nt)
      for (int m = mbot; m >= mtop; m--) {
        const int k = krcol + 2 * (m - 1), kms = k - incol;
        const int i2 = metal::max(metal::max(1, ktop - incol),
                                  kms - (krcol - incol) + 1);
        if (j < i2 || j > i4) continue;
        const T t1 = vt[m - 1], t2 = t1 * conj(va[m - 1]),
                t3 = t1 * conj(vb[m - 1]);
        const T r = T(E1(u, MS_KDU, j, kms + 1)) +
                    va[m - 1] * T(E1(u, MS_KDU, j, kms + 2)) +
                    vb[m - 1] * T(E1(u, MS_KDU, j, kms + 3));
        E1(u, MS_KDU, j, kms + 1) = T(E1(u, MS_KDU, j, kms + 1)) - r * t1;
        E1(u, MS_KDU, j, kms + 2) = T(E1(u, MS_KDU, j, kms + 2)) - r * t2;
        E1(u, MS_KDU, j, kms + 3) = T(E1(u, MS_KDU, j, kms + 3)) - r * t3;
      }
  }
  barrier();
  /* U on the rest: Uᴴ on the window's rows to its right, U on the
     columns of the rows above it and of Z; here those before column ce
     and the rows from r0, the log the others. */
  const int k1 = metal::max(1, ktop - incol);
  const int nu = (kdu - metal::max(0, ndcol - kbot)) - k1 + 1;
  if (nu <= 0) return;
  device const T *uk = &E1(u, MS_KDU, k1, k1);
  T x[MS_KDU];
  const int cend = wantt ? n : kbot;
  for (int j = jbot + 1 + t; j <= metal::min(cend, ce - 1); j += nt) {
    for (int p = 0; p < nu; p++) x[p] = E1(h, n, incol + k1 + p, j);
    for (int r = 0; r < nu; r++)
      E1(h, n, incol + k1 + r, j) =
          ms_dot<T>(uk + r * MS_KDU, 1, (thread const T *)x, 1, nu, true);
  }
  const int rtop = wantt ? 1 : ktop;
  for (int i = r0 + t; i < metal::max(ktop, incol); i += nt) {
    for (int p = 0; p < nu; p++) x[p] = E1(h, n, i, incol + k1 + p);
    for (int c = 0; c < nu; c++)
      E1(h, n, i, incol + k1 + c) =
          ms_dot<T>(uk + c * MS_KDU, 1, (thread const T *)x, 1, nu, false);
  }
  if (ce <= cend || rtop < r0 || wantz)
    ms_append(g, lg, entries, used, uk, MS_KDU, nu, incol + k1, ce, cend, rtop,
              r0, wantz);
  barrier();
}

/* Rows [r1] and [r2] of x over columns [c0, c1], and columns [c1] and
   [c2] over rows [r0, r1], rotated by [cs] and [sn]: x' = cs x + sn y,
   y' = cs y − sn̄ x (xROT). */
template <class T, class S>
static inline void rot_rows(grp g, device T *x, int ld, int r1, int r2, int c0,
                            int c1, float cs, S sn) {
  for (int j = c0 + g.tid; j <= c1; j += g.nthr) {
    const T a = E1(x, ld, r1, j), b = E1(x, ld, r2, j);
    E1(x, ld, r1, j) = cs * a + sn * b;
    E1(x, ld, r2, j) = cs * b - conj(sn) * a;
  }
}

template <class T, class S>
static inline void rot_cols(grp g, device T *x, int ld, int c1, int c2, int r0,
                            int r1, float cs, S sn) {
  for (int i = r0 + g.tid; i <= r1; i += g.nthr) {
    const T a = E1(x, ld, i, c1), b = E1(x, ld, i, c2);
    E1(x, ld, i, c1) = cs * a + sn * b;
    E1(x, ld, i, c2) = cs * b - conj(sn) * a;
  }
}

/* (I − τ u uᵀ) from the left on rows [r, r + 2] of x over columns
   [c0, c1], and from the right on columns [c, c + 2] over rows [r0, r1]
   (xLARFX): the units from [t0], [dt] apart, a group's threads or one. */
template <class P>
static inline void refl_rows(P x, int ld, int r, int c0, int c1,
                             thread const float *u, float tau, int t0,
                             int dt) {
  for (int j = c0 + t0; j <= c1; j += dt) {
    const float s = u[0] * E1(x, ld, r, j) + u[1] * E1(x, ld, r + 1, j) +
                    u[2] * E1(x, ld, r + 2, j);
    for (int p = 0; p < 3; p++)
      E1(x, ld, r + p, j) = E1(x, ld, r + p, j) - tau * u[p] * s;
  }
}

template <class P>
static inline void refl_cols(P x, int ld, int c, int r0, int r1,
                             thread const float *u, float tau, int t0,
                             int dt) {
  for (int i = r0 + t0; i <= r1; i += dt) {
    const float s = E1(x, ld, i, c) * u[0] + E1(x, ld, i, c + 1) * u[1] +
                    E1(x, ld, i, c + 2) * u[2];
    for (int p = 0; p < 3; p++)
      E1(x, ld, i, c + p) = E1(x, ld, i, c + p) - tau * s * u[p];
  }
}

/* X with TL X − X TR = scale B, TL of order [n1] and TR of [n2], each 1
   or 2, by elimination with complete pivoting (xLASY2, ISGN = −1, no
   transposes); x is 2 x 2, column-major. Whether a pivot was
   perturbed. */
static inline bool lasy2(int n1, int n2, thread const float *tl,
                         thread const float *tr, thread const float *b,
                         int ld, thread float &scale, thread float *x) {
  const float eps = 2 * lim::eps(), smlnum = lim::tiny() / eps, sgn = -1;
  bool info = false;
  const int k = n1 + n1 + n2 - 2;
#define L2(i, j) tl[(i) - 1 + ((j) - 1) * ld]
#define R2(i, j) tr[(i) - 1 + ((j) - 1) * ld]
#define B2(i, j) b[(i) - 1 + ((j) - 1) * ld]
  if (k == 1) {
    float tau1 = L2(1, 1) + sgn * R2(1, 1), bet = fabs_(tau1);
    if (bet <= smlnum) tau1 = bet = smlnum, info = true;
    scale = 1;
    const float gam = fabs_(B2(1, 1));
    if (smlnum * gam > bet) scale = 1 / gam;
    x[0] = (B2(1, 1) * scale) / tau1;
    return info;
  }
  if (k == 2 || k == 3) {
    float tmp[4], bt[2], smin;
    if (k == 2) {
      smin = fmax_(eps * fmax_(fmax_(fabs_(L2(1, 1)), fabs_(R2(1, 1))),
                               fmax_(fmax_(fabs_(R2(1, 2)), fabs_(R2(2, 1))),
                                     fabs_(R2(2, 2)))),
                   smlnum);
      tmp[0] = L2(1, 1) + sgn * R2(1, 1);
      tmp[3] = L2(1, 1) + sgn * R2(2, 2);
      tmp[1] = sgn * R2(1, 2);
      tmp[2] = sgn * R2(2, 1);
      bt[0] = B2(1, 1), bt[1] = B2(1, 2);
    } else {
      smin = fmax_(eps * fmax_(fmax_(fabs_(R2(1, 1)), fabs_(L2(1, 1))),
                               fmax_(fmax_(fabs_(L2(1, 2)), fabs_(L2(2, 1))),
                                     fabs_(L2(2, 2)))),
                   smlnum);
      tmp[0] = L2(1, 1) + sgn * R2(1, 1);
      tmp[3] = L2(2, 2) + sgn * R2(1, 1);
      tmp[1] = L2(2, 1);
      tmp[2] = L2(1, 2);
      bt[0] = B2(1, 1), bt[1] = B2(2, 1);
    }
    int ip = 0;
    for (int p = 1; p < 4; p++)
      if (fabs_(tmp[p]) > fabs_(tmp[ip])) ip = p;
    const int locu12[4] = {2, 3, 0, 1}, locl21[4] = {1, 0, 3, 2},
              locu22[4] = {3, 2, 1, 0};
    const bool xswap = ip >= 2, bswap = ip == 1 || ip == 3;
    float u11 = tmp[ip];
    if (fabs_(u11) <= smin) info = true, u11 = smin;
    const float u12 = tmp[locu12[ip]], l21 = tmp[locl21[ip]] / u11;
    float u22 = tmp[locu22[ip]] - u12 * l21;
    if (fabs_(u22) <= smin) info = true, u22 = smin;
    if (bswap) {
      const float tt = bt[1];
      bt[1] = bt[0] - l21 * tt;
      bt[0] = tt;
    } else
      bt[1] = bt[1] - l21 * bt[0];
    scale = 1;
    if ((2 * smlnum) * fabs_(bt[1]) > fabs_(u22) ||
        (2 * smlnum) * fabs_(bt[0]) > fabs_(u11)) {
      scale = 0.5f / fmax_(fabs_(bt[0]), fabs_(bt[1]));
      bt[0] *= scale, bt[1] *= scale;
    }
    float x2 = bt[1] / u22, x1 = bt[0] / u11 - (u12 / u11) * x2;
    if (xswap) {
      const float tt = x2;
      x2 = x1;
      x1 = tt;
    }
    x[0] = x1;
    if (n1 == 1)
      x[2] = x2;
    else
      x[1] = x2;
    return info;
  }
  float smin = fmax_(fmax_(fabs_(R2(1, 1)), fabs_(R2(1, 2))),
                     fmax_(fabs_(R2(2, 1)), fabs_(R2(2, 2))));
  smin = fmax_(smin, fmax_(fmax_(fabs_(L2(1, 1)), fabs_(L2(1, 2))),
                           fmax_(fabs_(L2(2, 1)), fabs_(L2(2, 2)))));
  smin = fmax_(eps * smin, smlnum);
  float a[16], bt[4], tmp[4];
  int jpiv[4];
#define A4(i, j) a[(i) - 1 + ((j) - 1) * 4]
  for (int p = 0; p < 16; p++) a[p] = 0;
  A4(1, 1) = L2(1, 1) + sgn * R2(1, 1);
  A4(2, 2) = L2(2, 2) + sgn * R2(1, 1);
  A4(3, 3) = L2(1, 1) + sgn * R2(2, 2);
  A4(4, 4) = L2(2, 2) + sgn * R2(2, 2);
  A4(1, 2) = L2(1, 2), A4(2, 1) = L2(2, 1);
  A4(3, 4) = L2(1, 2), A4(4, 3) = L2(2, 1);
  A4(1, 3) = sgn * R2(2, 1), A4(2, 4) = sgn * R2(2, 1);
  A4(3, 1) = sgn * R2(1, 2), A4(4, 2) = sgn * R2(1, 2);
  bt[0] = B2(1, 1), bt[1] = B2(2, 1), bt[2] = B2(1, 2), bt[3] = B2(2, 2);
  for (int i = 1; i <= 3; i++) {
    float xmax = 0;
    int ipsv = i, jpsv = i;
    for (int ip = i; ip <= 4; ip++)
      for (int jp = i; jp <= 4; jp++)
        if (fabs_(A4(ip, jp)) >= xmax) xmax = fabs_(A4(ip, jp)), ipsv = ip,
                                       jpsv = jp;
    if (ipsv != i) {
      for (int c = 1; c <= 4; c++) {
        const float tt = A4(ipsv, c);
        A4(ipsv, c) = A4(i, c);
        A4(i, c) = tt;
      }
      const float tt = bt[i - 1];
      bt[i - 1] = bt[ipsv - 1];
      bt[ipsv - 1] = tt;
    }
    if (jpsv != i)
      for (int r = 1; r <= 4; r++) {
        const float tt = A4(r, jpsv);
        A4(r, jpsv) = A4(r, i);
        A4(r, i) = tt;
      }
    jpiv[i - 1] = jpsv;
    if (fabs_(A4(i, i)) < smin) info = true, A4(i, i) = smin;
    for (int j = i + 1; j <= 4; j++) {
      A4(j, i) = A4(j, i) / A4(i, i);
      bt[j - 1] = bt[j - 1] - A4(j, i) * bt[i - 1];
      for (int c = i + 1; c <= 4; c++) A4(j, c) = A4(j, c) - A4(j, i) * A4(i, c);
    }
  }
  if (fabs_(A4(4, 4)) < smin) info = true, A4(4, 4) = smin;
  scale = 1;
  if ((8 * smlnum) * fabs_(bt[0]) > fabs_(A4(1, 1)) ||
      (8 * smlnum) * fabs_(bt[1]) > fabs_(A4(2, 2)) ||
      (8 * smlnum) * fabs_(bt[2]) > fabs_(A4(3, 3)) ||
      (8 * smlnum) * fabs_(bt[3]) > fabs_(A4(4, 4))) {
    scale = 0.125f / fmax_(fmax_(fabs_(bt[0]), fabs_(bt[1])),
                           fmax_(fabs_(bt[2]), fabs_(bt[3])));
    for (int p = 0; p < 4; p++) bt[p] *= scale;
  }
  for (int i = 1; i <= 4; i++) {
    const int k4 = 5 - i;
    const float tt = 1 / A4(k4, k4);
    tmp[k4 - 1] = bt[k4 - 1] * tt;
    for (int j = k4 + 1; j <= 4; j++)
      tmp[k4 - 1] = tmp[k4 - 1] - (tt * A4(k4, j)) * tmp[j - 1];
  }
  for (int i = 1; i <= 3; i++)
    if (jpiv[4 - i - 1] != 4 - i) {
      const float tt = tmp[4 - i - 1];
      tmp[4 - i - 1] = tmp[jpiv[4 - i - 1] - 1];
      tmp[jpiv[4 - i - 1] - 1] = tt;
    }
  x[0] = tmp[0], x[1] = tmp[1], x[2] = tmp[2], x[3] = tmp[3];
  return info;
#undef A4
#undef L2
#undef R2
#undef B2
}

/* A 2 x 2 diagonal block of T at (j, j) put in xLANV2's form, its
   rotation applied to T's rows and columns past it and to Q. */
static inline void ms_std(grp g, int n, device float *tm, device float *q,
                          int j) {
  barrier();
  float a = E1(tm, n, j, j), b = E1(tm, n, j, j + 1), c = E1(tm, n, j + 1, j),
        d = E1(tm, n, j + 1, j + 1), r1r, r1i, r2r, r2i, cs, sn;
  lanv2(a, b, c, d, r1r, r1i, r2r, r2i, cs, sn);
  barrier();
  if (g.tid == 0)
    E1(tm, n, j, j) = a, E1(tm, n, j, j + 1) = b, E1(tm, n, j + 1, j) = c,
                 E1(tm, n, j + 1, j + 1) = d;
  if (j + 2 <= n) rot_rows(g, tm, n, j, j + 1, j + 2, n, cs, sn);
  rot_cols(g, tm, n, j, j + 1, 1, j - 1, cs, sn);
  rot_cols(g, q, n, j, j + 1, 1, n, cs, sn);
  barrier();
}

/* c, s, r with [c s; −s c] [f; g] = [r; 0] (xLARTG). */
static inline void lartg(float f, float g, thread float &c, thread float &s,
                         thread float &r) {
  const float tiny = lim::tiny();
  const float lo = sqrt_(tiny), hi = sqrt_((1 / tiny) / 2);
  const float af = fabs_(f), ag = fabs_(g);
  if (g == 0) {
    c = 1;
    s = 0;
    r = f;
    return;
  }
  if (f == 0) {
    c = 0;
    s = g < 0 ? -1 : 1;
    r = ag;
    return;
  }
  float u = 1;
  if (!(af > lo && af < hi && ag > lo && ag < hi)) {
    u = fmin_(fmax_(fmax_(af, ag), tiny), 1 / tiny);
    f /= u;
    g /= u;
  }
  const float h = sqrt_(f * f + g * g), rr = f < 0 ? -h : h;
  c = fabs_(f) / h;
  s = g / rr;
  r = rr * u;
}

/* The adjacent diagonal blocks of T, of orders [n1] and [n2], at [j1]
   swapped by an orthogonal similarity, accumulated into Q (xLAEXC).
   Whether the swap was refused, T and Q then unchanged. */
static inline bool laexc(grp g, int n, device float *tm, device float *q,
                         int j1, int n1, int n2) {
  const int t = g.tid, nt = g.nthr;
  if (n1 == 0 || n2 == 0 || j1 + n1 > n) return false;
  const int j2 = j1 + 1, j3 = j1 + 2, j4 = j1 + 3;
  barrier();
  if (n1 == 1 && n2 == 1) {
    const float t11 = E1(tm, n, j1, j1), t22 = E1(tm, n, j2, j2);
    float cs, sn, r;
    lartg(E1(tm, n, j1, j2), t22 - t11, cs, sn, r);
    barrier();
    if (j3 <= n) rot_rows(g, tm, n, j1, j2, j3, n, cs, sn);
    rot_cols(g, tm, n, j1, j2, 1, j1 - 1, cs, sn);
    if (t == 0) E1(tm, n, j1, j1) = t22, E1(tm, n, j2, j2) = t11;
    rot_cols(g, q, n, j1, j2, 1, n, cs, sn);
    barrier();
    return false;
  }
  const int nd = n1 + n2;
  float d[16], x[4], scale, dnorm = 0;
  for (int j = 1; j <= 4; j++)
    for (int i = 1; i <= 4; i++) {
      const float v = i <= nd && j <= nd ? E1(tm, n, j1 + i - 1, j1 + j - 1) : 0;
      d[(i - 1) + (j - 1) * 4] = v;
      dnorm = fmax_(dnorm, fabs_(v));
    }
  const float eps = 2 * lim::eps(), smlnum = lim::tiny() / eps;
  const float thresh = fmax_(10 * eps * dnorm, smlnum);
  x[0] = x[1] = x[2] = x[3] = 0;
  lasy2(n1, n2, d, d + n1 + n1 * 4, d + n1 * 4, 4, scale, x);
  const int k = n1 + n1 + n2 - 3;
  barrier();
  if (k == 1) {
    float a = scale, b = x[0], c = x[2];
    const float tau = larfg3(3, c, a, b);
    const float u[3] = {a, b, 1};
    const float t11 = E1(tm, n, j1, j1);
    refl_rows((thread float *)d, 4, 1, 1, 3, u, tau, 0, 1);
    refl_cols((thread float *)d, 4, 1, 1, 3, u, tau, 0, 1);
    if (fmax_(fmax_(fabs_(d[2]), fabs_(d[6])), fabs_(d[10] - t11)) > thresh)
      return true;
    refl_rows(tm, n, j1, j1, n, u, tau, t, nt);
    barrier();
    refl_cols(tm, n, j1, 1, j2, u, tau, t, nt);
    refl_cols(q, n, j1, 1, n, u, tau, t, nt);
    barrier();
    if (t == 0)
      E1(tm, n, j3, j1) = 0, E1(tm, n, j3, j2) = 0, E1(tm, n, j3, j3) = t11;
  } else if (k == 2) {
    float a = -x[0], b = -x[1], c = scale;
    const float tau = larfg3(3, a, b, c);
    const float u[3] = {1, b, c};
    const float t33 = E1(tm, n, j3, j3);
    refl_rows((thread float *)d, 4, 1, 1, 3, u, tau, 0, 1);
    refl_cols((thread float *)d, 4, 1, 1, 3, u, tau, 0, 1);
    if (fmax_(fmax_(fabs_(d[1]), fabs_(d[2])), fabs_(d[0] - t33)) > thresh)
      return true;
    refl_cols(tm, n, j1, 1, j3, u, tau, t, nt);
    refl_cols(q, n, j1, 1, n, u, tau, t, nt);
    barrier();
    refl_rows(tm, n, j1, j2, n, u, tau, t, nt);
    barrier();
    if (t == 0)
      E1(tm, n, j1, j1) = t33, E1(tm, n, j2, j1) = 0, E1(tm, n, j3, j1) = 0;
  } else {
    float a = -x[0], b = -x[1], c = scale;
    const float tau1 = larfg3(3, a, b, c);
    const float u1[3] = {1, b, c};
    const float tmp = -tau1 * (x[2] + u1[1] * x[3]);
    float a2 = -tmp * u1[1] - x[3], b2 = -tmp * u1[2], c2 = scale;
    const float tau2 = larfg3(3, a2, b2, c2);
    const float u2[3] = {1, b2, c2};
    refl_rows((thread float *)d, 4, 1, 1, 4, u1, tau1, 0, 1);
    refl_cols((thread float *)d, 4, 1, 1, 4, u1, tau1, 0, 1);
    refl_rows((thread float *)d, 4, 2, 1, 4, u2, tau2, 0, 1);
    refl_cols((thread float *)d, 4, 2, 1, 4, u2, tau2, 0, 1);
    if (fmax_(fmax_(fabs_(d[2]), fabs_(d[6])), fmax_(fabs_(d[3]), fabs_(d[7]))) >
        thresh)
      return true;
    refl_rows(tm, n, j1, j1, n, u1, tau1, t, nt);
    barrier();
    refl_cols(tm, n, j1, 1, j4, u1, tau1, t, nt);
    barrier();
    refl_rows(tm, n, j2, j1, n, u2, tau2, t, nt);
    barrier();
    refl_cols(tm, n, j2, 1, j4, u2, tau2, t, nt);
    refl_cols(q, n, j1, 1, n, u1, tau1, t, nt);
    refl_cols(q, n, j2, 1, n, u2, tau2, t, nt);
    barrier();
    if (t == 0)
      E1(tm, n, j3, j1) = 0, E1(tm, n, j3, j2) = 0, E1(tm, n, j4, j1) = 0,
                   E1(tm, n, j4, j2) = 0;
  }
  barrier();
  if (n2 == 2) ms_std(g, n, tm, q, j1);
  if (n1 == 2) ms_std(g, n, tm, q, j1 + n2);
  return false;
}

/* The diagonal block of T at [ifst] moved to [ilst] by swaps of
   adjacent blocks, accumulated into Q (xTREXC); ifst and ilst become
   the block's first rows. Whether a swap was refused, ilst then where
   the block stopped. */
static inline bool trexc(grp g, int n, device float *tm, device float *q,
                         thread int &ifst, thread int &ilst) {
  barrier();
  if (n <= 1) return false;
  if (ifst > 1 && E1(tm, n, ifst, ifst - 1) != 0) ifst--;
  int nbf = ifst < n && E1(tm, n, ifst + 1, ifst) != 0 ? 2 : 1;
  if (ilst > 1 && E1(tm, n, ilst, ilst - 1) != 0) ilst--;
  const int nbl = ilst < n && E1(tm, n, ilst + 1, ilst) != 0 ? 2 : 1;
  if (ifst == ilst) return false;
  int here = ifst;
  if (ifst < ilst) {
    if (nbf == 2 && nbl == 1) ilst--;
    if (nbf == 1 && nbl == 2) ilst++;
    do {
      if (nbf == 1 || nbf == 2) {
        const int nbnext =
            here + nbf + 1 <= n && E1(tm, n, here + nbf + 1, here + nbf) != 0
                ? 2
                : 1;
        if (laexc(g, n, tm, q, here, nbf, nbnext)) {
          ilst = here;
          return true;
        }
        here += nbnext;
        if (nbf == 2 && E1(tm, n, here + 1, here) == 0) nbf = 3;
      } else {
        int nbnext =
            here + 3 <= n && E1(tm, n, here + 3, here + 2) != 0 ? 2 : 1;
        if (laexc(g, n, tm, q, here + 1, 1, nbnext)) {
          ilst = here;
          return true;
        }
        if (nbnext == 1) {
          laexc(g, n, tm, q, here, 1, nbnext);
          here++;
        } else {
          if (E1(tm, n, here + 2, here + 1) == 0) nbnext = 1;
          if (nbnext == 2) {
            if (laexc(g, n, tm, q, here, 1, nbnext)) {
              ilst = here;
              return true;
            }
            here += 2;
          } else {
            laexc(g, n, tm, q, here, 1, 1);
            laexc(g, n, tm, q, here + 1, 1, 1);
            here += 2;
          }
        }
      }
    } while (here < ilst);
  } else {
    do {
      if (nbf == 1 || nbf == 2) {
        const int nbnext =
            here >= 3 && E1(tm, n, here - 1, here - 2) != 0 ? 2 : 1;
        if (laexc(g, n, tm, q, here - nbnext, nbnext, nbf)) {
          ilst = here;
          return true;
        }
        here -= nbnext;
        if (nbf == 2 && E1(tm, n, here + 1, here) == 0) nbf = 3;
      } else {
        int nbnext = here >= 3 && E1(tm, n, here - 1, here - 2) != 0 ? 2 : 1;
        if (laexc(g, n, tm, q, here - nbnext, nbnext, 1)) {
          ilst = here;
          return true;
        }
        if (nbnext == 1) {
          laexc(g, n, tm, q, here, nbnext, 1);
          here--;
        } else {
          if (E1(tm, n, here, here - 1) == 0) nbnext = 1;
          if (nbnext == 2) {
            if (laexc(g, n, tm, q, here - 1, 2, 1)) {
              ilst = here;
              return true;
            }
            here -= 2;
          } else {
            laexc(g, n, tm, q, here, 1, 1);
            laexc(g, n, tm, q, here - 1, 1, 1);
            here -= 2;
          }
        }
      }
    } while (here > ilst);
  }
  ilst = here;
  return false;
}

/* c, s, r with [c s; −s̄ c] [f; g] = [r; 0], c real (xLARTG). */
static inline void clartg(cf f, cf g, thread float &c, thread cf &s,
                          thread cf &r) {
  if (g == C(0, 0)) {
    c = 1, s = C(0, 0), r = f;
    return;
  }
  const float g1 = mag(g);
  if (f == C(0, 0)) {
    c = 0, s = conj(g) / g1, r = C(g1, 0);
    return;
  }
  const float f1 = mag(f), d = hypot_(f1, g1);
  const cf ph = f / f1;
  c = f1 / d;
  s = ph * conj(g) / d;
  r = ph * d;
}

/* Complex: the diagonal element of T at [ifst] moved to [ilst] by
   rotations of adjacent ones, accumulated into Q (xTREXC). */
static inline bool trexc(grp g, int n, device cf *tm, device cf *q,
                         thread int &ifst, thread int &ilst) {
  if (n <= 1 || ifst == ilst) return false;
  const int step = ifst < ilst ? 1 : -1;
  const int k0 = ifst < ilst ? ifst : ifst - 1, k1 = ifst < ilst ? ilst - 1 : ilst;
  for (int k = k0;; k += step) {
    barrier();
    const cf t11 = E1(tm, n, k, k), t22 = E1(tm, n, k + 1, k + 1);
    float cs;
    cf sn, r;
    clartg(E1(tm, n, k, k + 1), t22 - t11, cs, sn, r);
    barrier();
    if (k + 2 <= n) rot_rows(g, tm, n, k, k + 1, k + 2, n, cs, sn);
    rot_cols(g, tm, n, k, k + 1, 1, k - 1, cs, conj(sn));
    if (g.tid == 0) E1(tm, n, k, k) = t22, E1(tm, n, k + 1, k + 1) = t11;
    rot_cols(g, q, n, k, k + 1, 1, n, cs, conj(sn));
    if (k == k1) break;
  }
  barrier();
  return false;
}

/* xLAQR3's deflation of the window T's eigenvalues whose spike element
   s V(1, ·) is negligible, the others moved to T's top: ns, the
   undeflated count, from [jw]; rows below [infqr] are converged. */
static inline int ms_deflate(grp g, int jw, device float *tw, device float *vw,
                             float s, int infqr, float smlnum, float ulp) {
  int ns = jw, ilst = infqr + 1;
  while (ilst <= ns) {
    barrier();
    const bool bulge = ns > 1 && E1(tw, jw, ns, ns - 1) != 0;
    if (!bulge) {
      float foo = fabs_(E1(tw, jw, ns, ns));
      if (foo == 0) foo = fabs_(s);
      if (fabs_(s * E1(vw, jw, 1, ns)) <= fmax_(smlnum, ulp * foo)) {
        ns--;
        continue;
      }
      int ifst = ns;
      trexc(g, jw, tw, vw, ifst, ilst);
      ilst++;
    } else {
      float foo = fabs_(E1(tw, jw, ns, ns)) +
                  sqrt_(fabs_(E1(tw, jw, ns, ns - 1))) *
                      sqrt_(fabs_(E1(tw, jw, ns - 1, ns)));
      if (foo == 0) foo = fabs_(s);
      if (fmax_(fabs_(s * E1(vw, jw, 1, ns)), fabs_(s * E1(vw, jw, 1, ns - 1))) <=
          fmax_(smlnum, ulp * foo)) {
        ns -= 2;
        continue;
      }
      int ifst = ns;
      trexc(g, jw, tw, vw, ifst, ilst);
      ilst += 2;
    }
  }
  return ns;
}

static inline int ms_deflate(grp g, int jw, device cf *tw, device cf *vw, cf s,
                             int infqr, float smlnum, float ulp) {
  int ns = jw, ilst = infqr + 1;
  for (int knt = infqr + 1; knt <= jw; knt++) {
    barrier();
    float foo = mag1(cf(E1(tw, jw, ns, ns)));
    if (foo == 0) foo = mag1(s);
    if (mag1(s) * mag1(cf(E1(vw, jw, 1, ns))) <= fmax_(smlnum, ulp * foo)) {
      ns--;
      continue;
    }
    int ifst = ns;
    trexc(g, jw, tw, vw, ifst, ilst);
    ilst++;
  }
  return ns;
}

/* xLAQR3's sort of T's undeflated blocks [infqr + 1, ns] by decreasing
   magnitude: a bubble sort that a refused swap stops at the pair. */
static inline void ms_sort(grp g, int jw, device float *tw, device float *vw,
                           int ns, int infqr) {
  bool sorted = false;
  int i = ns + 1;
  while (!sorted) {
    sorted = true;
    const int kend = i - 1;
    barrier();
    i = infqr + 1;
    int k = i == ns || E1(tw, jw, i + 1, i) == 0 ? i + 1 : i + 2;
    while (k <= kend) {
      barrier();
      const float evi =
          k == i + 1 ? fabs_(E1(tw, jw, i, i))
                     : fabs_(E1(tw, jw, i, i)) +
                           sqrt_(fabs_(E1(tw, jw, i + 1, i))) *
                               sqrt_(fabs_(E1(tw, jw, i, i + 1)));
      const float evk =
          k == kend || E1(tw, jw, k + 1, k) == 0
              ? fabs_(E1(tw, jw, k, k))
              : fabs_(E1(tw, jw, k, k)) + sqrt_(fabs_(E1(tw, jw, k + 1, k))) *
                                              sqrt_(fabs_(E1(tw, jw, k, k + 1)));
      if (evi >= evk)
        i = k;
      else {
        sorted = false;
        int ifst = i, ilst = k;
        i = trexc(g, jw, tw, vw, ifst, ilst) ? k : ilst;
      }
      barrier();
      k = i == kend || E1(tw, jw, i + 1, i) == 0 ? i + 1 : i + 2;
    }
  }
}

static inline void ms_sort(grp g, int jw, device cf *tw, device cf *vw, int ns,
                           int infqr) {
  for (int i = infqr + 1; i <= ns; i++) {
    barrier();
    int ifst = i;
    for (int j = i + 1; j <= ns; j++)
      if (mag1(cf(E1(tw, jw, j, j))) > mag1(cf(E1(tw, jw, ifst, ifst))))
        ifst = j;
    int ilst = i;
    if (ifst != ilst) trexc(g, jw, tw, vw, ifst, ilst);
  }
}

/* The window's eigenvalues [infqr + 1, jw] into wr and wi from [kwtop]
   (from 1): a 2 x 2 block's by xLANV2. Thread 0 writes. */
static inline void ms_values(grp g, int jw, device const float *tw, int kwtop,
                             int infqr, device float *wr, device float *wi) {
  barrier();
  if (g.tid == 0)
    for (int i = jw; i >= infqr + 1;) {
      if (i == infqr + 1 || E1(tw, jw, i, i - 1) == 0) {
        wr[kwtop + i - 2] = E1(tw, jw, i, i), wi[kwtop + i - 2] = 0;
        i--;
        continue;
      }
      float a = E1(tw, jw, i - 1, i - 1), b = E1(tw, jw, i - 1, i),
            c = E1(tw, jw, i, i - 1), d = E1(tw, jw, i, i), r1r, r1i, r2r,
            r2i, cs, sn;
      lanv2(a, b, c, d, r1r, r1i, r2r, r2i, cs, sn);
      wr[kwtop + i - 3] = r1r, wi[kwtop + i - 3] = r1i;
      wr[kwtop + i - 2] = r2r, wi[kwtop + i - 2] = r2i;
      i -= 2;
    }
  barrier();
}

static inline void ms_values(grp g, int jw, device const cf *tw, int kwtop,
                             int infqr, device float *wr, device float *wi) {
  barrier();
  for (int i = infqr + 1 + g.tid; i <= jw; i += g.nthr) {
    const cf x = E1(tw, jw, i, i);
    wr[kwtop + i - 2] = x.re, wi[kwtop + i - 2] = x.im;
  }
  barrier();
}

/* An early deflation (xLAQR3) of the active block [ktop, kbot]'s last
   [nw] rows: [ld] rows deflated, [ls] undeflated values for shifts in
   wr and wi before them. The window's Schur form stops after [window]
   jw² bulge positions, its unconverged rows deflating nothing. V on the
   rest goes to [lg] but on the MS_NSR rows above the window. */
template <class T>
static inline void ms_aed(grp g, threadgroup float *sh, bool wantt, bool wantz,
                          int n, int ktop, int kbot, int nw, device T *h,
                          device T *z, device float *wr, device float *wi,
                          thread const ms_ws<T> &m, int window, thread int &ls,
                          thread int &ld, thread const ms_log<T> &lg,
                          thread int &entries, thread long &used) {
  const int t = g.tid, nt = g.nthr;
  const float ulp = 2 * lim::eps(), smlnum = lim::tiny() * (float(n) / ulp);
  const int jw = metal::min(nw, kbot - ktop + 1), kwtop = kbot - jw + 1;
  barrier();
  T s = kwtop == ktop ? elt<T>(0) : T(E1(h, n, kwtop, kwtop - 1));
  if (kbot == kwtop) {
    const T x = E1(h, n, kwtop, kwtop);
    ls = 1, ld = 0;
    const bool tiny = mag1(s) <= fmax_(smlnum, ulp * mag1(x));
    if (tiny) ls = 0, ld = 1;
    barrier();
    if (t == 0) {
      wr[kwtop - 1] = re(x), wi[kwtop - 1] = im(x);
      if (tiny && kwtop > ktop) E1(h, n, kwtop, kwtop - 1) = elt<T>(0);
    }
    barrier();
    return;
  }
  device T *tw = m.tw, *vw = m.vw;
  for (int p = t; p < jw * jw; p += nt) {
    const int i = p % jw + 1, j = p / jw + 1;
    E1(tw, jw, i, j) =
        j >= i - 1 ? T(E1(h, n, kwtop + i - 1, kwtop + j - 1)) : elt<T>(0);
    E1(vw, jw, i, j) = elt<T>(i == j ? 1 : 0);
  }
  barrier();
  qr_state st;
  st.phase = NX_SP_EIG_BEGIN, st.i = jw - 1, st.l = 0, st.its = 0,
  st.kdefl = 0;
  lahqr(g, st, true, jw, 0, jw - 1, tw, wr + kwtop - 1, wi + kwtop - 1, vw, 30,
        1 << 30, window * jw * jw);
  const int infqr = st.phase == NX_SP_EIG_FAILED ? st.i + 1 : 0;
  barrier();
  if (t == 0) {
    for (int j = 1; j <= jw - 3; j++)
      E1(tw, jw, j + 2, j) = E1(tw, jw, j + 3, j) = elt<T>(0);
    if (jw > 2) E1(tw, jw, jw, jw - 2) = elt<T>(0);
  }
  int ns = ms_deflate(g, jw, tw, vw, s, infqr, smlnum, ulp);
  if (ns == 0) s = elt<T>(0);
  if (ns < jw) ms_sort(g, jw, tw, vw, ns, infqr);
  ms_values(g, jw, tw, kwtop, infqr, wr, wi);
  if (ns < jw || s == elt<T>(0)) {
    if (ns > 1 && !(s == elt<T>(0))) {
      /* The spike reflected to its first element, then T to Hessenberg
         form again (xGEHRD), each reflector into V. */
      device T *w1 = m.w1, *w2 = m.w2;
      for (int i = t; i < ns; i += nt) w1[i] = conj(T(E1(vw, jw, 1, i + 1)));
      barrier();
      const T tau = reflector<T>(g, w1, w1 + 1, ns - 1, 1, sh);
      if (t == 0) w1[0] = elt<T>(1);
      for (int p = t; p < jw * jw; p += nt) {
        const int i = p % jw + 1, j = p / jw + 1;
        if (i >= j + 2) E1(tw, jw, i, j) = elt<T>(0);
      }
      barrier();
      larf_left(g, w1, conj(tau), ns, jw, tw, jw);
      larf_right(g, w1, tau, ns, ns, tw, jw);
      larf_right(g, w1, tau, jw, ns, vw, jw);
      for (int i = 1; i <= ns - 1; i++) {
        const T ti =
            reflector<T>(g, &E1(tw, jw, i + 1, i),
                         &E1(tw, jw, metal::min(i + 2, jw), i), ns - i - 1, 1, sh);
        for (int p = t; p < ns - i; p += nt)
          w2[p] = p == 0 ? elt<T>(1) : T(E1(tw, jw, i + 1 + p, i));
        barrier();
        larf_right(g, w2, ti, ns, ns - i, &E1(tw, jw, 1, i + 1), jw);
        larf_left(g, w2, conj(ti), ns - i, jw - i, &E1(tw, jw, i + 1, i + 1),
                  jw);
        larf_right(g, w2, ti, jw, ns - i, &E1(vw, jw, 1, i + 1), jw);
      }
    }
    barrier();
    if (t == 0 && kwtop > 1)
      E1(h, n, kwtop, kwtop - 1) = s * conj(T(E1(vw, jw, 1, 1)));
    for (int p = t; p < jw * jw; p += nt) {
      const int i = p % jw + 1, j = p / jw + 1;
      if (j >= i - 1)
        E1(h, n, kwtop + i - 1, kwtop + j - 1) = T(E1(tw, jw, i, j));
    }
    barrier();
    /* V on the rest: on the columns of the rows above the window and of
       Z, Vᴴ on the window's rows to its right; here the rows [band,
       kwtop), whose trailing block the next sweep's shifts may read
       (ms_shifts), the log the others. */
    const int band = metal::max(ktop, kwtop - MS_NSR);
    const int rtop = wantt ? 1 : ktop;
    T x[MS_NWMAX];
    for (int i = band + t; i < kwtop; i += nt) {
      for (int p = 0; p < jw; p++) x[p] = E1(h, n, i, kwtop + p);
      for (int c = 0; c < jw; c++)
        E1(h, n, i, kwtop + c) = ms_dot<T>(&E1(vw, jw, 1, c + 1), 1,
                                           (thread const T *)x, 1, jw, false);
    }
    if (rtop < band || (wantt && kbot < n) || wantz)
      ms_append(g, lg, entries, used, vw, jw, jw, kwtop, kbot + 1,
                wantt ? n : kbot, rtop, band, wantz);
    barrier();
  }
  ld = jw - ns;
  ls = ns - infqr;
}

/* xLAQR0's shifts for a sweep of [ktop, kbot] (from 1), at most [ns]
   of them in wr and wi from [ks], which the early deflation's values
   begin: exceptional ones every MS_KEXSH-th iteration without
   deflation, else the deflation's, or the eigenvalues of the trailing
   ns x ns block where too few are left, its Schur form stopped after
   [window] ns² positions as an early deflation's is, its rows not yet
   converged then giving none. Returns the first shift; ns becomes the
   shifts' even count. Thread 0 writes. */
static inline int ms_shifts(grp g, int n, device float *h, device float *wr,
                            device float *wi, device float *sc, int ktop,
                            int kbot, int ks, thread int &ns, int ndfl,
                            int window) {
  const int t = g.tid;
  barrier();
  if (ndfl % MS_KEXSH == 0) {
    ks = kbot - ns + 1;
    if (t == 0) {
      for (int i = kbot; i >= metal::max(ks + 1, ktop + 2); i -= 2) {
        const float ss = fabs_(E1(h, n, i, i - 1)) + fabs_(E1(h, n, i - 1, i - 2));
        float aa = 0.75f * ss + E1(h, n, i, i), bb = ss, cc = -0.4375f * ss,
              dd = aa, r1r, r1i, r2r, r2i, cs, sn;
        lanv2(aa, bb, cc, dd, r1r, r1i, r2r, r2i, cs, sn);
        wr[i - 2] = r1r, wi[i - 2] = r1i, wr[i - 1] = r2r, wi[i - 1] = r2i;
      }
      if (ks == ktop) {
        wr[ks] = E1(h, n, ks + 1, ks + 1), wi[ks] = 0;
        wr[ks - 1] = wr[ks], wi[ks - 1] = wi[ks];
      }
    }
  } else {
    if (kbot - ks + 1 <= ns / 2) {
      ks = kbot - ns + 1;
      const int m = ns;
      for (int p = t; p < m * m; p += g.nthr)
        sc[p] = E1(h, n, ks + p % m, ks + p / m);
      barrier();
      qr_state st;
      st.phase = NX_SP_EIG_BEGIN, st.i = m - 1, st.l = 0, st.its = 0,
      st.kdefl = 0;
      lahqr(g, st, false, m, 0, m - 1, sc, wr + ks - 1, wi + ks - 1,
            (device float *)nullptr, 30, 1 << 30, window * m * m);
      ks += st.phase == NX_SP_EIG_FAILED ? st.i + 1 : 0;
      barrier();
      if (ks >= kbot) {
        if (t == 0) {
          float aa = E1(h, n, kbot - 1, kbot - 1), cc = E1(h, n, kbot, kbot - 1),
                bb = E1(h, n, kbot - 1, kbot), dd = E1(h, n, kbot, kbot), r1r,
                r1i, r2r, r2i, cs, sn;
          lanv2(aa, bb, cc, dd, r1r, r1i, r2r, r2i, cs, sn);
          wr[kbot - 2] = r1r, wi[kbot - 2] = r1i;
          wr[kbot - 1] = r2r, wi[kbot - 1] = r2i;
        }
        ks = kbot - 1;
      }
    }
    barrier();
    if (t == 0) {
      if (kbot - ks + 1 > ns) {
        bool sorted = false;
        for (int k = kbot; k >= ks + 1 && !sorted; k--) {
          sorted = true;
          for (int i = ks; i <= k - 1; i++)
            if (fabs_(wr[i - 1]) + fabs_(wi[i - 1]) <
                fabs_(wr[i]) + fabs_(wi[i])) {
              sorted = false;
              float x = wr[i - 1];
              wr[i - 1] = wr[i], wr[i] = x;
              x = wi[i - 1];
              wi[i - 1] = wi[i], wi[i] = x;
            }
        }
      }
      for (int i = kbot; i >= ks + 2; i -= 2)
        if (wi[i - 1] != -wi[i - 2]) {
          float x = wr[i - 1];
          wr[i - 1] = wr[i - 2], wr[i - 2] = wr[i - 3], wr[i - 3] = x;
          x = wi[i - 1];
          wi[i - 1] = wi[i - 2], wi[i - 2] = wi[i - 3], wi[i - 3] = x;
        }
    }
  }
  barrier();
  if (t == 0 && kbot - ks + 1 == 2 && wi[kbot - 1] == 0) {
    const float hb = E1(h, n, kbot, kbot);
    if (fabs_(wr[kbot - 1] - hb) < fabs_(wr[kbot - 2] - hb))
      wr[kbot - 2] = wr[kbot - 1];
    else
      wr[kbot - 1] = wr[kbot - 2];
  }
  ns = metal::min(ns, kbot - ks + 1);
  ns -= ns % 2;
  ks = kbot - ns + 1;
  barrier();
  /* xLAQR5's order: each pair of shifts adjacent. */
  if (t == 0)
    for (int i = ks; i <= ks + ns - 3; i += 2)
      if (wi[i - 1] != -wi[i]) {
        float x = wr[i - 1];
        wr[i - 1] = wr[i], wr[i] = wr[i + 1], wr[i + 1] = x;
        x = wi[i - 1];
        wi[i - 1] = wi[i], wi[i] = wi[i + 1], wi[i + 1] = x;
      }
  barrier();
  return ks;
}

static inline int ms_shifts(grp g, int n, device cf *h, device float *wr,
                            device float *wi, device cf *sc, int ktop,
                            int kbot, int ks, thread int &ns, int ndfl,
                            int window) {
  const int t = g.tid;
  barrier();
  if (ndfl % MS_KEXSH == 0) {
    ks = kbot - ns + 1;
    if (t == 0)
      for (int i = kbot; i >= ks + 1; i -= 2) {
        const cf w =
            cf(E1(h, n, i, i)) + C(0.75f * mag1(cf(E1(h, n, i, i - 1))), 0);
        wr[i - 1] = wr[i - 2] = w.re, wi[i - 1] = wi[i - 2] = w.im;
      }
  } else {
    if (kbot - ks + 1 <= ns / 2) {
      ks = kbot - ns + 1;
      const int m = ns;
      for (int p = t; p < m * m; p += g.nthr)
        sc[p] = E1(h, n, ks + p % m, ks + p / m);
      barrier();
      qr_state st;
      st.phase = NX_SP_EIG_BEGIN, st.i = m - 1, st.l = 0, st.its = 0,
      st.kdefl = 0;
      lahqr(g, st, false, m, 0, m - 1, sc, wr + ks - 1, wi + ks - 1,
            (device cf *)nullptr, 30, 1 << 30, window * m * m);
      ks += st.phase == NX_SP_EIG_FAILED ? st.i + 1 : 0;
      barrier();
      if (ks >= kbot) {
        if (t == 0) {
          const cf a0 = E1(h, n, kbot - 1, kbot - 1), c0 = E1(h, n, kbot, kbot - 1),
                   b0 = E1(h, n, kbot - 1, kbot), d0 = E1(h, n, kbot, kbot);
          const float s = mag1(a0) + mag1(c0) + mag1(b0) + mag1(d0);
          const cf aa = a0 / s, cc = c0 / s, bb = b0 / s, dd = d0 / s;
          const cf tr2 = (aa + dd) / 2.0f;
          const cf det = (aa - tr2) * (dd - tr2) - bb * cc;
          const cf rt = csqrt(-det);
          const cf w1 = (tr2 + rt) * s, w2 = (tr2 - rt) * s;
          wr[kbot - 2] = w1.re, wi[kbot - 2] = w1.im;
          wr[kbot - 1] = w2.re, wi[kbot - 1] = w2.im;
        }
        ks = kbot - 1;
      }
    }
    barrier();
    if (t == 0 && kbot - ks + 1 > ns) {
      bool sorted = false;
      for (int k = kbot; k >= ks + 1 && !sorted; k--) {
        sorted = true;
        for (int i = ks; i <= k - 1; i++)
          if (fabs_(wr[i - 1]) + fabs_(wi[i - 1]) <
              fabs_(wr[i]) + fabs_(wi[i])) {
            sorted = false;
            float x = wr[i - 1];
            wr[i - 1] = wr[i], wr[i] = x;
            x = wi[i - 1];
            wi[i - 1] = wi[i], wi[i] = x;
          }
      }
    }
  }
  barrier();
  if (t == 0 && kbot - ks + 1 == 2) {
    const cf hb = E1(h, n, kbot, kbot);
    const cf w1 = C(wr[kbot - 2], wi[kbot - 2]), w2 = C(wr[kbot - 1], wi[kbot - 1]);
    if (mag1(w2 - hb) < mag1(w1 - hb))
      wr[kbot - 2] = wr[kbot - 1], wi[kbot - 2] = wi[kbot - 1];
    else
      wr[kbot - 1] = wr[kbot - 2], wi[kbot - 1] = wi[kbot - 2];
  }
  ns = metal::min(ns, kbot - ks + 1);
  ns -= ns % 2;
  ks = kbot - ns + 1;
  barrier();
  return ks;
}

/* The bulges' reflectors kept between windows: τ, then v's tail, a bulge
   each, after U and the shifts' copy. */
template <class T> static inline device T *ms_bulges(thread const ms_ws<T> &m) {
  return m.w2 + MS_NWMAX;
}

/* A launch's allowance of links a matrix and the units' charges against
   it: a window of MS_NSR shifts, an early deflation, a position of a
   small block's double-shift sweep and a row of a small block's start;
   and its caps: [q] double-shift sweeps and [epoch] windows' worth of
   MS_NSR shifts. */
struct ms_allowance {
  long allow, win, aed, pos, row;
  int q, epoch;
};

/* One launch of the multishift QR on matrix [ws]'s H of rows [lo, hi] (from
   0) past MS_NMIN, its state in the iteration's words. Each unit charges
   [al]: a window its shifts' share of [al.win], an early deflation with the
   next sweep's shifts [al.aed], a double-shift sweep of a block of MS_NMIN
   rows or less [al.pos] a row of the block, a block's start [al.row] a row.
   The launch stops before a unit whose charge would pass [al.allow], at its
   cap of windows or before a window its log has no room for, after an early
   deflation and at a sweep's end, and runs its first unit whatever its
   charge. Its windows' band runs from its first window's top row to one past
   the last column of the windows its cap allows. A
   small block's limit is [itq] max(10, k) sweeps on a block of order k. The
   limits: [lsw] sweeps, [lsw] + max(10, h) early deflations and [lsh] shifts
   times their blocks' order. The stop that ends the launch is counted in the
   state's NX_SP_EIG_MS_ENDS words. H is cleared below its subdiagonal before
   the first launch (eig_clears). */
template <class T>
static inline void ms_epoch(grp g, threadgroup float *sh,
                            thread const eig_ws<T> &ws, bool wantt, int n,
                            int lo, int hi, int itq, ms_allowance al, long lsw,
                            long lsh, int window) {
  const int t = g.tid;
  device int *st = ws.st;
  device T *h = ws.h, *z = wantt ? ws.z : nullptr;
  const ms_ws<T> m = ms_of(ws);
  const int ilo = lo + 1, ihi = hi + 1;
  const long lae = lsw + metal::max(10, hi - lo + 1);
  const int nwmax = metal::min(MS_NWMAX, (n - 1) / 3);
  int nsmax = metal::min(MS_NSR, (n - 3) / 6);
  nsmax -= nsmax % 2;
  qr_state s = state_of(st);
  if (s.phase == NX_SP_EIG_BEGIN) {
    s.phase = NX_SP_EIG_RUN;
    if (t == 0) {
      st[NX_SP_EIG_MS_MODE] = NX_SP_MS_ITER;
      st[NX_SP_EIG_MS_KBOT] = ihi;
      st[NX_SP_EIG_MS_NDFL] = 1;
      st[NX_SP_EIG_MS_NDEC] = -1;
      st[NX_SP_EIG_MS_NW] = nwmax;
      st[NX_SP_EIG_MS_SWEPT] = 0;
      st[NX_SP_EIG_MS_AEDS] = 0;
      st[NX_SP_EIG_MS_SHIFTED] = 0;
      st[NX_SP_EIG_MS_SHIFTED_HI] = 0;
    }
    barrier();
  }
  int mode = st[NX_SP_EIG_MS_MODE], kbot = st[NX_SP_EIG_MS_KBOT];
  int ndfl = st[NX_SP_EIG_MS_NDFL], ndec = st[NX_SP_EIG_MS_NDEC];
  int nw = st[NX_SP_EIG_MS_NW], ktop = st[NX_SP_EIG_MS_KTOP];
  int ns = st[NX_SP_EIG_MS_NS], ks = st[NX_SP_EIG_MS_KS];
  int incol = st[NX_SP_EIG_MS_INCOL];
  long sweeps = st[NX_SP_EIG_MS_SWEPT], done_aeds = st[NX_SP_EIG_MS_AEDS];
  ulong shifts = ulong(uint(st[NX_SP_EIG_MS_SHIFTED])) |
                 (ulong(uint(st[NX_SP_EIG_MS_SHIFTED_HI])) << 32);
  int phase = s.phase, wins = 0, qleft = al.q, end = NX_SP_END_ALLOW;
  long spent = 0;
  const ms_log<T> lg = ms_log_of(ws, n);
  int entries = 0, ce = 0, r0 = 0;
  long used = 0;
  for (;;) {
    if (mode == NX_SP_MS_SWEEP) {
      const long charge = (al.win * ns + MS_NSR - 1) / MS_NSR;
      const int kdu = 2 * ns;
      if (wins >= MS_NSR * al.epoch) {
        end = NX_SP_END_WINDOWS;
        break;
      }
      if (entries == MS_LOGN || used + long(kdu) * kdu > lg.cap) {
        end = NX_SP_END_LOG;
        break;
      }
      if (spent > 0 && spent + charge > al.allow) break;
      spent += charge;
      if (wins == 0) {
        const int left = (kbot - 2 - incol) / ns + 1;
        const int kw = metal::min((MS_NSR * al.epoch + ns - 1) / ns, left);
        ce = metal::min(incol + ns * (kw - 1) + kdu, kbot) + 1;
        r0 = metal::max(ktop, incol);
      }
      T vt[MS_NSR / 2], va[MS_NSR / 2], vb[MS_NSR / 2];
      device T *bv = ms_bulges(m);
      for (int p = 0; p < MS_NSR / 2; p++)
        vt[p] = bv[p], va[p] = bv[MS_NSR / 2 + p], vb[p] = bv[MS_NSR + p];
      ms_window(g, wantt, wantt, n, ktop, kbot, ns, incol, h, z, ws.wr, ws.wi,
                ks, m.u, vt, va, vb, ce, r0, lg, entries, used);
      if (t == 0)
        for (int p = 0; p < MS_NSR / 2; p++)
          bv[p] = vt[p], bv[MS_NSR / 2 + p] = va[p], bv[MS_NSR + p] = vb[p];
      barrier();
      wins += ns;
      incol += ns;
      if (incol > kbot - 2) {
        /* A sweep's end ends the launch. */
        mode = NX_SP_MS_ITER;
        end = NX_SP_END_SWEEP;
        break;
      }
      continue;
    }
    if (mode == NX_SP_MS_SMALL) {
      /* With no sweeps left, lahqr still begins the block (its start is
         not in the saved state) and stops before its first sweep. */
      const long sweep = long(kbot - ktop + 1) * al.pos;
      const int its0 = s.its;
      const int fit = int(metal::min(long(qleft), (al.allow - spent) / sweep));
      lahqr(g, s, wantt, n, ktop - 1, kbot - 1, h, ws.wr, ws.wi, z, itq,
            metal::max(fit, 0), -1, false);
      const int swept = s.its - its0;
      qleft -= metal::min(qleft, swept);
      spent += swept * sweep;
      if (s.phase == NX_SP_EIG_FAILED) {
        phase = NX_SP_EIG_FAILED;
        end = NX_SP_END_DONE;
        break;
      }
      if (s.phase != NX_SP_EIG_DONE) {
        if (qleft == 0) end = NX_SP_END_STEPS;
        break;
      }
      mode = NX_SP_MS_ITER;
      kbot = ktop - 1;
      s.phase = NX_SP_EIG_RUN;
      continue;
    }
    if (kbot < ilo) {
      phase = NX_SP_EIG_DONE;
      end = NX_SP_END_DONE;
      break;
    }
    barrier();
    int k = kbot;
    while (k > ilo && !(T(E1(h, n, k, k - 1)) == elt<T>(0))) k--;
    ktop = k;
    if (kbot - ktop + 1 <= MS_NMIN) {
      /* A small block: the double-shift QR, its own limit. */
      const long charge = long(kbot - ktop + 1) * al.row;
      if (spent > 0 && spent + charge > al.allow) break;
      spent += charge;
      mode = NX_SP_MS_SMALL;
      s.phase = NX_SP_EIG_BEGIN, s.i = kbot - 1, s.l = ktop - 1, s.its = 0,
      s.kdefl = 0;
      continue;
    }
    if (spent > 0 && spent + al.aed > al.allow) break;
    spent += al.aed;
    if (done_aeds >= lae) {
      phase = NX_SP_EIG_FAILED;
      end = NX_SP_END_DONE;
      break;
    }
    const int nh = kbot - ktop + 1, nwupbd = metal::min(nh, nwmax);
    nw = ndfl < MS_KEXNW ? metal::min(nwupbd, MS_NWR)
                         : metal::min(nwupbd, 2 * nw);
    if (nw < nwmax) {
      if (nw >= nh - 1)
        nw = nh;
      else {
        const int kwtop = kbot - nw + 1;
        if (mag1(T(E1(h, n, kwtop, kwtop - 1))) >
            mag1(T(E1(h, n, kwtop - 1, kwtop - 2))))
          nw++;
      }
    }
    if (ndfl < MS_KEXNW)
      ndec = -1;
    else if (ndec >= 0 || nw >= nwupbd) {
      ndec++;
      if (nw - ndec < 2) ndec = 0;
      nw -= ndec;
    }
    int ls, ld;
    ms_aed(g, sh, wantt, wantt, n, ktop, kbot, nw, h, z, ws.wr, ws.wi, m,
           window, ls, ld, lg, entries, used);
    done_aeds++;
    kbot -= ld;
    ks = kbot - ls + 1;
    if (ld == 0 || (100 * ld <= nw * MS_NIBBLE &&
                    kbot - ktop + 1 > metal::min(MS_NMIN, nwmax))) {
      ns = metal::min(metal::min(nsmax, MS_NSR), metal::max(2, kbot - ktop));
      ns -= ns % 2;
      ks = ms_shifts(g, n, h, ws.wr, ws.wi, m.sc, ktop, kbot, ks, ns, ndfl,
                      window);
      if (ns >= 2 && ktop < kbot) {
        const ulong add = ulong(ns) * ulong(kbot - ktop + 1);
        if (sweeps >= lsw || shifts + add > ulong(lsh)) {
          phase = NX_SP_EIG_FAILED;
          end = NX_SP_END_DONE;
          break;
        }
        sweeps++;
        shifts += add;
        barrier();
        if (t == 0 && ktop + 2 <= kbot) E1(h, n, ktop + 2, ktop) = elt<T>(0);
        mode = NX_SP_MS_SWEEP;
        incol = ktop - ns + 1;
      }
    }
    ndfl = ld > 0 ? 1 : ndfl + 1;
    /* The next unit reads the rows above the window, whose V is in the
       log. */
    end = NX_SP_END_AEDS;
    break;
  }
  barrier();
  if (t == 0) {
    st[NX_SP_EIG_MS_LOG] = entries;
    st[NX_SP_EIG_PHASE] = phase;
    st[NX_SP_EIG_I] = s.i;
    st[NX_SP_EIG_L] = s.l;
    st[NX_SP_EIG_ITS] = s.its;
    st[NX_SP_EIG_KDEFL] = s.kdefl;
    st[NX_SP_EIG_MS_MODE] = mode;
    st[NX_SP_EIG_MS_KBOT] = kbot;
    st[NX_SP_EIG_MS_NDFL] = ndfl;
    st[NX_SP_EIG_MS_NDEC] = ndec;
    st[NX_SP_EIG_MS_NW] = nw;
    st[NX_SP_EIG_MS_KTOP] = ktop;
    st[NX_SP_EIG_MS_NS] = ns;
    st[NX_SP_EIG_MS_KS] = ks;
    st[NX_SP_EIG_MS_INCOL] = incol;
    st[NX_SP_EIG_MS_SWEPT] = int(sweeps);
    st[NX_SP_EIG_MS_AEDS] = int(done_aeds);
    st[NX_SP_EIG_MS_SHIFTED] = int(uint(shifts));
    st[NX_SP_EIG_MS_SHIFTED_HI] = int(uint(shifts >> 32));
    st[NX_SP_EIG_MS_ENDS + end]++;
  }
  barrier();
}

/* QR: one launch's work on each matrix still iterating, its state read
   and written back: at most [q] double-shift sweeps where balancing
   leaves an H of MS_NMIN rows or less, [itq] max(10, h) in all; else a
   launch of the multishift QR within [al] (ms_epoch), [ms_sweeps] (⌈m/16⌉ + 10)
   sweeps and [ms_shifts] m (m + 186) shifts times their blocks' order in
   all, m = max(10, h). One group a matrix. */
template <class T>
static inline void eig_qr(grp g, long gx, long ngx, threadgroup float *sh,
                          device uchar *wsp, device float *v, int n, int itq,
                          int q, ms_allowance al, int ms_sweeps, int ms_shifts,
                          int window, ulong per, long first, long count) {
  const bool vectors = v != nullptr;
  for (long b = first + gx; b < count; b += ngx) {
    const eig_ws<T> ws = eig_of<T>(wsp, b, n, per, v);
    qr_state s = state_of(ws.st);
    /* The drain before this launch applied the log. */
    if (g.tid == 0) ws.st[NX_SP_EIG_MS_LOG] = 0;
    if (s.phase == NX_SP_EIG_DONE || s.phase == NX_SP_EIG_FAILED) continue;
    const int lo = ws.ok[2], hi = ws.ok[3], h = hi - lo + 1;
    if (h > MS_NMIN) {
      const long m = metal::max(10, h);
      ms_epoch(g, sh, ws, vectors, n, lo, hi, itq, al,
               long(ms_sweeps) * ((m + 15) / 16 + 10),
               long(ms_shifts) * m * (m + 186), window);
      continue;
    }
    lahqr(g, s, vectors, n, lo, hi, ws.h, ws.wr, ws.wi, ws.z, itq, q);
    barrier();
    if (g.tid == 0) {
      ws.st[NX_SP_EIG_PHASE] = s.phase;
      ws.st[NX_SP_EIG_I] = s.i;
      ws.st[NX_SP_EIG_L] = s.l;
      ws.st[NX_SP_EIG_ITS] = s.its;
      ws.st[NX_SP_EIG_KDEFL] = s.kdefl;
    }
    barrier();
  }
}

/* Drain: the log of each matrix's last launch of the multishift QR
   (ms_log) applied in order, a thread a unit: of each matrix's
   [units] = 2n, or 3n with Z, unit k < n takes the left factors on H's
   column k + 1, unit n + k the right ones on H's row k + 1 and unit 2n + k
   those on Z's row k + 1, each where the entry's bounds take it, through
   the group's ms_dot. The units from [first] to [count] − 1. */
template <class T>
static inline void eig_drain(grp g, long gx, long ngx, device uchar *wsp,
                             device float *v, int n, ulong per, long first,
                             long count) {
  const bool small = is_small(count);
  const long units = long(v ? 3 : 2) * n;
  for (long q = first + gx * g.nthr + g.tid; q < count; q += ngx * g.nthr) {
    long b = q;
    const long u = split(b, units, small);
    const int kind = int(u / n), k = int(u % n) + 1;
    const eig_ws<T> ws = eig_of<T>(wsp, b, n, per, v);
    const ms_log<T> lg = ms_log_of(ws, n);
    const int entries = ws.st[NX_SP_EIG_MS_LOG];
    device T *m = kind == 2 ? ws.z : ws.h;
    T x[MS_NWMAX];
    for (int e = 0; e < entries; e++) {
      device const int *d = lg.hd + e * MS_LOGW;
      const int nu = d[0], f = d[1];
      device const T *fu = lg.fs + d[7];
      if (kind == 0) {
        if (k < d[2] || k > d[3]) continue;
        for (int p = 0; p < nu; p++) x[p] = E1(m, n, f + p, k);
        for (int r = 0; r < nu; r++)
          E1(m, n, f + r, k) =
              ms_dot<T>(fu + r * nu, 1, (thread const T *)x, 1, nu, true);
        continue;
      }
      if (kind == 1 ? k < d[4] || k >= d[5] : d[6] == 0) continue;
      for (int p = 0; p < nu; p++) x[p] = E1(m, n, k, f + p);
      for (int c = 0; c < nu; c++)
        E1(m, n, k, f + c) =
            ms_dot<T>(fu + c * nu, 1, (thread const T *)x, 1, nu, false);
    }
  }
}

/* w: the eigenvalues scaled back, NaN for a matrix that is not finite or
   whose iteration failed or did not finish in the launches it had, which
   ok then records. Eigenvalues outside [lo, hi] are the isolated
   diagonal; lahqr set the others. A pair's
   imaginary part below 2^-126 in magnitude scaled back is 2^-126, its
   sign kept: the values stay a pair, as their vectors are, and a
   smaller one would read as 0 in the device's own arithmetic. One group
   a matrix. */
template <class T>
static inline void eig_w(grp g, long gx, long ngx, device float *w,
                         device int *ends, device uchar *wsp, int n,
                         ulong per, long first, long count) {
  const int t = g.tid, nt = g.nthr;
  for (long b = first + gx; b < count; b += ngx) {
    const eig_ws<T> ws = eig_of<T>(wsp, b, n, per);
    device const T *h = ws.h;
    const bool ok = ws.ok[0] && ws.st[NX_SP_EIG_PHASE] == NX_SP_EIG_DONE;
    const int e = ws.ok[1], lo = ws.ok[2], hi = ws.ok[3];
    barrier();
    if (t == 0) ws.ok[0] = ok;
    for (int j = t; ok && j < n; j += nt)
      if (j < lo || j > hi)
        ws.wr[j] = re(T(M(h, j, j))), ws.wi[j] = im(T(M(h, j, j)));
    barrier();
    for (int j = t; j < n; j += nt) {
      const float x = ok ? scaled(ws.wr[j], -e) + 0.0f : nan_();
      float y = ok ? scaled(ws.wi[j], -e) + 0.0f : nan_();
      if (!real_of<T>::cplx() && ok && ws.wi[j] != 0 && y == 0)
        y = copysign_(lim::eta(), ws.wi[j]);
      w[2 * (ulong(b) * n + j)] = x;
      w[2 * (ulong(b) * n + j) + 1] = y;
    }
    const int kinds = NX_SP_EIG_STATE - NX_SP_EIG_MS_ENDS;
    for (int k = t; ends && k < kinds; k += nt)
      ends[ulong(b) * kinds + k] = ws.st[NX_SP_EIG_MS_ENDS + k];
    barrier();
  }
}

static inline float cabs1(cf x) { return fabs_(x.re) + fabs_(x.im); }

/* Vectors: X by blocked back substitution. X's columns are xTREVC3's
   (one an eigenvalue; on reals a pair's real and imaginary parts in its
   two columns), solved in blocks of EIG_VB rows from the bottom. A 2 x 2
   block of S belongs to the block of its lower row, so block r, rows
   [r0, r1), may solve row r0 − 1 too, and a group holds rows
   [r0 − 1, r1), one a thread. A row of block r is block r's for column
   c where it lies in [r0, r1) and is not the upper row of a 2 x 2 block
   (or c's own pair) whose lower row r1 the block below solved, or where
   it is r0 − 1 and this block solves it; each row has one owner. */

/* x 2^e for e <= 0: past EIG_FLUSH every finite float flushes to zero,
   and ldexp_ takes exponents down to about −500 alone. */
#define EIG_FLUSH (-300)
static inline cf eig_scaled(cf x, int e) {
  return scaled(x, metal::max(e, EIG_FLUSH));
}

/* Whether row [k], the last of the rows a block holds, belongs to the
   block below for a column whose eigenvalue's last row is [ki]. */
template <class T>
static inline bool eig_below(device const T *s, int n, int k, int ki,
                             bool cplx) {
  return !cplx && k + 1 <= ki && k + 1 < n && re(T(M(s, k + 1, k))) != 0;
}

/* The exponent table: a column's scale after each block, as a power of
   two, at the scratch's start; P after it. */
static inline device int *eig_scales(device uchar *s) {
  return (device int *)s;
}

/* Column block [kb]'s columns [j0, j1) and its first column c0 = max(j0
   − 1, 0). */
struct eig_cols {
  int j0, j1, c0;
};

static inline eig_cols eig_cols_of(int n, int kb) {
  const int j1 = n - kb * eig_bw(n), j0 = metal::max(j1 - eig_bw(n), 0);
  return {j0, j1, metal::max(j0 - 1, 0)};
}

/* X's block of columns [j0 − 1, j1), n rows each: column c of X at
   column c − j0 + 1 of the block, so that M(xb, i, c) is X(i, c). */
template <class P> static inline P eig_xb(P x, int n, int j0) {
  return x - long(j0 - 1) * n;
}

/* X zeroed but for each eigenvalue's own rows, set as xTREVC3 sets
   them: 1, or a pair's x1 = 1 or −wi / c and x2 = wi / b · i or i, over
   column block [kb]'s columns from c0. A thread an element, the
   matrices' elements from [first] to [count] − 1, column-major. */
template <class T>
static inline void eig_xinit(grp g, long gx, long ngx, device uchar *wsp,
                             int n, int kb, ulong per, long first,
                             long count) {
  const bool cplx = real_of<T>::cplx();
  const bool small = is_small(count);
  const eig_cols cs = eig_cols_of(n, kb);
  const long els = long(n) * (cs.j1 - cs.c0);
  for (long q = first + gx * g.nthr + g.tid; q < count; q += ngx * g.nthr) {
    long b = q;
    long e = split(b, els, small);
    const int k = int(split(e, n, small)), c = cs.c0 + int(e);
    const eig_ws<T> ws = eig_of<T>(wsp, b, n, per);
    device const T *s = ws.h;
    device const float *wi = ws.wi;
    float vr = 0, vi = 0;
    if (cplx || wi[c] == 0) {
      if (k == c) vr = 1;
    } else {
      /* Column top holds the pair's real parts, column ki its imaginary
         parts. */
      const int top = wi[c] > 0 ? c : c - 1, ki = top + 1;
      const float bb = re(T(M(s, top, ki))), cc = re(T(M(s, ki, top)));
      const bool by_b = fabs_(bb) >= fabs_(cc);
      const cf x1 = by_b ? C(1, 0) : C(-wi[top] / cc, 0),
               x2 = by_b ? C(0, wi[top] / bb) : C(0, 1);
      const cf v = k == top ? x1 : k == ki ? x2 : C(0, 0);
      vr = c == top ? v.re : v.im;
    }
    device T *xm = eig_xb(ws.x, n, cs.j0);
    M(xm, k, c) = cplx ? elt<T>(vr, vi) : elt<T>(vr);
  }
}

/* Column [c]'s element [k] of X as a complex number: on reals a pair's
   parts from its columns [top] and [ki]. */
template <class T>
static inline cf eig_xat(device const T *xm, int n, int k, int top, int ki,
                         bool cplx, bool pair) {
  if (cplx) return C(re(T(M(xm, k, ki))), im(T(M(xm, k, ki))));
  return C(re(T(M(xm, k, top))), pair ? re(T(M(xm, k, ki))) : 0.0f);
}

template <class T>
static inline void eig_xput(device T *xm, int n, int k, int top, int ki,
                            bool cplx, bool pair, cf v) {
  if (cplx) {
    M(xm, k, ki) = elt<T>(v.re, v.im);
    return;
  }
  M(xm, k, top) = elt<T>(v.re);
  if (pair) M(xm, k, ki) = elt<T>(v.im);
}

/* Block [r]'s rows of the back substitution, a group a column c >=
   max(r0 − 1, j0 − 1) of column block [kb] of each matrix (units from
   [first] to [count] − 1), the row
   steps whose lower row lies in the [q] rows from row r1 − 1 − [from]
   down. A row step is xTREVC3's for a 1 x 1 or 2 x 2 block of S: every
   thread reads the block's published rows and decides its solution and
   the scalings alike, then scales its own row and subtracts the block's
   columns of S from it. A scaling is xTREVC3's factor rounded down to a
   power of two, so that it is exact; a column's exponent after each
   block is kept in the table. The round that reaches r0 scales the rows
   above to the block's exponent, writes P, block r's rows of c and zeros
   elsewhere, NX_SP_HALF rows from r0 − 1, for the product that updates
   the rows above; at r = 0 it brings each lower row from its owner's
   exponent to the column's. On reals a pair's group is its second's,
   writing both columns; column j0 − 1 is the block's only as a pair's
   first, and column j1 − 1 as a pair's first is the block's to the
   right. */
template <class T>
static inline void eig_block(grp g, long gx, long ngx, threadgroup float *sh,
                             device uchar *wsp, int n, ulong per, int kb,
                             int r, int from, int q, long first, long count) {
  const bool cplx = real_of<T>::cplx();
  const int t = g.tid, nt = g.nthr;
  const float ulp = 2 * lim::eps();
  const float smlnum = lim::tiny() * (float(n) / ulp),
              bignum = (1 - ulp) / smlnum;
  const int r0 = r * EIG_VB, r1 = metal::min(n, r0 + EIG_VB), lo = r0 - 1;
  const eig_cols cs = eig_cols_of(n, kb);
  const int c0 = metal::max(lo, cs.c0), blocks = (n + EIG_VB - 1) / EIG_VB;
  const bool last = from + q >= r1 - r0;
  const int k = lo + t;
  const bool small = is_small(count);
  for (long u = first + gx; u < count; u += ngx) {
    long b = u;
    const int c = c0 + int(split(b, cs.j1 - c0, small));
    const eig_ws<T> ws = eig_of<T>(wsp, b, n, per);
    if (!ws.ok[0]) continue;
    device const T *s = ws.h;
    device const float *wr = ws.wr, *wi = ws.wi;
    device T *xm = eig_xb(ws.x, n, cs.j0);
    device int *tab = eig_scales(ws.s) + ulong(c - cs.j0 + 1) * blocks;
    device T *pm =
        (device T *)((device int *)ws.s + eig_scale_words(n)) +
        ulong(c - c0) * NX_SP_HALF;
    if (!cplx && wi[c] > 0) {
      /* The pair's second does it, or for column j1 − 1 the block to the
         right did. */
      if (c == cs.j1 - 1 && last && r0 > 1) pm[t] = elt<T>(0.0f);
      continue;
    }
    if (c < r0 || c < cs.j0) {
      /* Column r0 − 1 starts in the block above, and column j0 − 1 not
         as a pair's first is the block's to the left: none of its rows
         is this block's. */
      if (last && r0 > 1) pm[t] = elt<T>(0.0f);
      continue;
    }
    const bool pair = !cplx && wi[c] != 0;
    const int ki = c, top = pair ? ki - 1 : ki;
    const bool starts = ki < r1;
    const cf lambda = C(wr[top], wi[top]);
    const float smin = fmax_(ulp * cabs1(lambda), smlnum);
    const bool holds = k >= 0 && k < r1 && k <= ki &&
                       !(k == r1 - 1 && eig_below(s, n, k, ki, cplx));
    const int start = starts ? 0 : tab[r + 1];
    const int base = from == 0 ? start : tab[r];
    int de = 0;
    cf xk = holds ? eig_xat(xm, n, k, top, ki, cplx, pair) : C(0, 0);
    /* The own rows' terms on the block's rows below top. */
    if (starts && from == 0 && holds && k < top) {
      const cf x1 = eig_xat(xm, n, top, top, ki, cplx, pair);
      xk -= x1 * C(re(T(M(s, k, top))), im(T(M(s, k, top))));
      if (pair) {
        const cf x2 = eig_xat(xm, n, ki, top, ki, cplx, pair);
        xk -= x2 * C(re(T(M(s, k, ki))), 0);
      }
    }
    int j = metal::min(r1 - 1 - from, top - 1);
    const int stop = r1 - 1 - from - q;
    /* A first row whose block's lower row ran before: the block ran
       there. A column's first row, top − 1, never is (S(top, top − 1)
       is 0). */
    if (j > stop && j >= r0 && j < top - 1 && eig_below(s, n, j, ki, cplx))
      j--;
    while (j > stop && j >= r0) {
      const bool block = !cplx && j > 0 && re(T(M(s, j, j - 1))) != 0;
      const int j0 = block ? j - 1 : j;
      barrier();
      if (k == j0) sh[0] = xk.re, sh[1] = xk.im;
      if (k == j) sh[2] = xk.re, sh[3] = xk.im;
      barrier();
      const cf xa = C(sh[0], sh[1]), xb = C(sh[2], sh[3]);
      /* The exponents of the scalings that fire, which every row k <= ki
         takes in turn, and the block's rows after them. */
      int e = 0;
      cf y0, y1;
      float xmax;
      if (!block) {
        cf d = C(re(T(M(s, j, j))), im(T(M(s, j, j)))) - lambda;
        if (cabs1(d) < smin) d = C(smin, 0);
        const float dm = cabs1(d), xj = cabs1(xb);
        cf v = xb;
        if (dm < 1 && xj > 1 && xj > bignum * dm) {
          const int e1 = -ilogb_(xj) - 1;
          e += e1;
          v = scaled(v, e1);
        }
        y1 = cdiv(v, d);
        y0 = y1;
        xmax = cabs1(y1);
      } else {
        /* The 2 x 2 block by elimination with complete pivoting
           (xLALN2). */
        four e4;
        e4.v0 = C(re(T(M(s, j0, j0))), 0) - lambda;
        e4.v1 = C(re(T(M(s, j0, j))), 0);
        e4.v2 = C(re(T(M(s, j, j0))), 0);
        e4.v3 = C(re(T(M(s, j, j))), 0) - lambda;
        int p = 0;
        for (int q4 = 1; q4 < 4; q4++)
          if (cabs1(e4[q4]) > cabs1(e4[p])) p = q4;
        if (cabs1(e4[p]) < smin) p = 0;
        const int pr = p / 2, pc = p % 2;
        cf u11 = e4[p], l21, u12, u22;
        if (cabs1(u11) < smin) {
          u11 = C(smin, 0);
          l21 = u12 = C(0, 0);
          u22 = C(smin, 0);
        } else {
          l21 = cdiv(e4[(1 - pr) * 2 + pc], u11);
          u12 = e4[pr * 2 + 1 - pc];
          u22 = e4[(1 - pr) * 2 + 1 - pc] - l21 * u12;
          if (cabs1(u22) < smin) u22 = C(smin, 0);
        }
        cf b1 = pr == 0 ? xa : xb, b2 = (pr == 0 ? xb : xa) - l21 * b1;
        const float bm = fmax_(cabs1(b1), cabs1(b2)),
                    um = fmin_(cabs1(u22), cabs1(u11));
        if (um < 1 && bm > 1 && bm > bignum * um) {
          const int e1 = -ilogb_(bm) - 1;
          e += e1;
          b1 = scaled(b1, e1);
          b2 = scaled(b2, e1);
        }
        const cf z2 = cdiv(b2, u22), z1 = cdiv(b1 - u12 * z2, u11);
        /* Row j0 + pc takes z1, the other z2. */
        y0 = pc == 0 ? z1 : z2;
        y1 = pc == 0 ? z2 : z1;
        xmax = fmax_(cabs1(z1), cabs1(z2));
        float emax = 0;
        for (int q4 = 0; q4 < 4; q4++) emax = fmax_(emax, cabs1(e4[q4]));
        if (xmax > 1 && emax > 1 && xmax > bignum / emax) {
          const int e2 = ilogb_(emax) - ilogb_(bignum) - 1;
          e += e2;
          y0 = scaled(y0, e2);
          y1 = scaled(y1, e2);
          xmax = ldexp_(xmax, e2);
        }
      }
      const float cmax = fmax_(ws.cn[j], ws.cn[j0]);
      if (xmax > 1 && cmax > bignum / xmax) {
        const int e3 = -ilogb_(xmax) - 1;
        e += e3;
        y0 = scaled(y0, e3);
        y1 = scaled(y1, e3);
      }
      de += e;
      if (holds) {
        if (k == j)
          xk = y1;
        else if (k == j0)
          xk = y0;
        else {
          if (e != 0) xk = eig_scaled(xk, e);
          if (k < j0) {
            xk -= y1 * C(re(T(M(s, k, j))), im(T(M(s, k, j))));
            if (block) xk -= y0 * C(re(T(M(s, k, j0))), 0);
          }
        }
      }
      j = j0 - 1;
    }
    if (holds) eig_xput(xm, n, k, top, ki, cplx, pair, xk);
    /* Every thread has read the exponent before it moves. */
    barrier();
    if (t == 0) tab[r] = base + de;
    if (!last) continue;
    /* The rows above to the block's exponent, before the product adds
       its terms at that exponent. */
    const int dblock = base + de - start;
    if (dblock != 0)
      for (int i = t; i < lo; i += nt)
        eig_xput(xm, n, i, top, ki, cplx, pair,
                 eig_scaled(eig_xat(xm, n, i, top, ki, cplx, pair), dblock));
    /* P, which only a product past row 1 reads. */
    if (r0 > 1) {
      const bool mine =
          holds && (k >= r0 || eig_below(s, n, k, ki, cplx));
      const cf pv = mine ? xk : C(0, 0);
      if (cplx)
        pm[t] = elt<T>(pv.re, pv.im);
      else if (!pair)
        pm[t] = elt<T>(pv.re);
      else {
        pm[t - NX_SP_HALF] = elt<T>(pv.re);
        pm[t] = elt<T>(pv.im);
      }
    }
    if (r != 0 || blocks == 1) continue;
    /* Each lower row from its owner's exponent to the column's. */
    const int fin = base + de;
    for (int i = r1 - 1 + t; i <= ki; i += nt) {
      const int hb = i / EIG_VB;
      const int owner =
          i == hb * EIG_VB + EIG_VB - 1 && eig_below(s, n, i, ki, cplx)
              ? hb + 1
              : hb;
      const int sh_e = owner == 0 ? 0 : fin - tab[owner];
      if (sh_e != 0)
        eig_xput(xm, n, i, top, ki, cplx, pair,
                 eig_scaled(eig_xat(xm, n, i, top, ki, cplx, pair), sh_e));
    }
  }
}

/* Z's columns [j0, j1) of column block [kb] from its Y = Z(:, 0:j1)
   X(0:j1, [j0 − 1, j1)), the products of Y's blocks kb mod 2, after X's
   block in the workspace; on reals, column j1 − 1, where it is a pair's
   first whose second is j1, from the block to the right's Y, its first
   column, the pair's whole: this block's X left that column out, and Z's
   column j1 was gone when this block's product ran. A thread an element
   of the matrices' columns, column-major, from [first] to [count] − 1. */
template <class T>
static inline void eig_zcopy(grp g, long gx, long ngx, device uchar *wsp,
                             device float *v, int n, int kb, ulong per,
                             long first, long count) {
  const bool cplx = real_of<T>::cplx();
  const bool small = is_small(count);
  const eig_cols cs = eig_cols_of(n, kb);
  const long blk = long(n) * (eig_bw(n) + 1);
  const long els = long(n) * (cs.j1 - cs.j0);
  for (long q = first + gx * g.nthr + g.tid; q < count; q += ngx * g.nthr) {
    long b = q;
    long e = split(b, els, small);
    const int i = int(split(e, n, small)), c = cs.j0 + int(e);
    const eig_ws<T> ws = eig_of<T>(wsp, b, n, per, v);
    device const T *y = ws.x + blk * (1 + kb % 2);
    const bool right = !cplx && kb > 0 && c == cs.j1 - 1 && ws.wi[c] > 0;
    M(ws.z, i, c) = right ? T((ws.x + blk * (1 + (kb - 1) % 2))[i])
                          : T(M(eig_xb(y, n, cs.j0), i, c));
  }
}

/* Z X, which the substitution's copies left in Z, into H's place
   row-major for eig_finish. A thread an element, the matrices' elements
   from [first] to [count] − 1, column-major. */
template <class T>
static inline void eig_zx(grp g, long gx, long ngx, device uchar *wsp,
                          device float *v, int n, ulong per, long first,
                          long count) {
  const bool small = is_small(count);
  const long nn = long(n) * n;
  for (long q = first + gx * g.nthr + g.tid; q < count; q += ngx * g.nthr) {
    long b = q;
    long e = split(b, nn, small);
    const int i = int(split(e, n, small)), j = int(e);
    const eig_ws<T> ws = eig_of<T>(wsp, b, n, per, v);
    ws.h[ulong(i) * n + j] = M(ws.z, i, j);
  }
}

/* The column norms of S's strict upper part, which back substitution
   reads to avoid overflow: one thread a column. */
template <class T>
static inline void eig_norms(grp g, long gx, long ngx, device uchar *wsp,
                             int n, ulong per, long first, long count) {
  const bool small = is_small(count);
  for (long q = first + gx * g.nthr + g.tid; q < count; q += ngx * g.nthr) {
    long b = q;
    const int j = int(split(b, n, small));
    const eig_ws<T> ws = eig_of<T>(wsp, b, n, per);
    device const T *s = ws.h;
    float c = 0;
    for (int i = 0; i < j; i++) c += mag1(T(M(s, i, j)));
    ws.cn[j] = c;
  }
}

/* Column j of Z X at row i, as a complex number: on reals a pair's real
   and imaginary parts, columns j and j + 1. */
static inline cf zx_at(device const float *y, int n, int i, int j, bool cplx,
                       bool pair) {
  if (cplx) return C(y[2 * (ulong(i) * n + j)], y[2 * (ulong(i) * n + j) + 1]);
  return C(y[ulong(i) * n + j], pair ? y[ulong(i) * n + j + 1] : 0.0f);
}

/* Finish: [vo], from Z X row-major in H's place (eig_zx), columns
   made of largest |re| + |im| 1, the balancing undone, unit norm and
   largest element real; NaN where the matrix failed. A group a column
   b n + j of matrix b, its rows split over the threads, its sums and
   largest values by sp_block.h's trees in [sh] and [si], NX_SP_HALF
   words each; the permutation's swaps by one thread in their order. On
   reals a pair's group is its first's, writing both columns. vo holds
   complex numbers of float parts; on reals Z X is real. */
static inline void eig_finish(grp g, long gx, long ngx, threadgroup float *sh,
                              threadgroup int *si, device float *vo,
                              device uchar *wsp, int n, bool cplx, ulong per,
                              long first, long count) {
  const int t = g.tid, nt = g.nthr;
  const ulong nn = ulong(n) * n;
  const bool small = is_small(count);
  for (long u = first + gx; u < count; u += ngx) {
    long b = u;
    const int j = int(split(b, n, small));
    const eig_ws<float> ws =
        eig_of<float>(wsp, b, n, per, nullptr, (cplx ? 2 : 1) * sizeof(float));
    device float *v = vo + 2 * ulong(b) * nn;
    if (!ws.ok[0]) {
      for (int i = t; i < n; i += nt)
        v[2 * (ulong(i) * n + j)] = v[2 * (ulong(i) * n + j) + 1] = nan_();
      continue;
    }
    device const float *y = (device const float *)ws.h;
    const int lo = ws.ok[2], hi = ws.ok[3];
    device const float *wi = ws.wi, *scale = ws.scale;
    if (!cplx && wi[j] < 0) continue;
    const bool pair = !cplx && wi[j] > 0;
    float emax = 0;
    for (int i = t; i < n; i += nt)
      emax = fmax_(emax, cabs1(zx_at(y, n, i, j, cplx, pair)));
    emax = bmax(g, emax, sh);
    const float f = emax > 0 ? 1 / emax : 1.0f;
    /* Balancing undone: rows [lo, hi] scaled, the others swapped back in
       the order they were swapped out. */
    for (int i = t; i < n; i += nt) {
      cf c = zx_at(y, n, i, j, cplx, pair) * f;
      if (i >= lo && i <= hi && lo < hi) c = c * scale[i];
      v[2 * (ulong(i) * n + j)] = c.re;
      v[2 * (ulong(i) * n + j) + 1] = c.im;
    }
    barrier();
    if (t == 0)
      for (int p = 0; p < n; p++) {
        const int i = p < lo ? lo - 1 - p : p;
        if (i >= lo && i <= hi) continue;
        const int k = int(scale[i]);
        if (k == i) continue;
        device float *x = v + 2 * (ulong(i) * n + j),
                     *z = v + 2 * (ulong(k) * n + j);
        const float a0 = x[0], a1 = x[1];
        x[0] = z[0], x[1] = z[1], z[0] = a0, z[1] = a1;
      }
    barrier();
    /* Unit norm, scaled by the largest part, and the element of largest
       magnitude, the first of equals, made real and positive. */
    float big = 0;
    for (int i = t; i < n; i += nt)
      big = fmax_(big, fmax_(fabs_(v[2 * (ulong(i) * n + j)]),
                             fabs_(v[2 * (ulong(i) * n + j) + 1])));
    big = bmax(g, big, sh);
    float q = 0;
    for (int i = t; i < n; i += nt) {
      const float a0 = v[2 * (ulong(i) * n + j)] / big,
                  a1 = v[2 * (ulong(i) * n + j) + 1] / big;
      q += a0 * a0 + a1 * a1;
    }
    const float nrm = big * sqrt_(bsum(g, q, sh));
    /* A thread's first row, so that a column of NaN, which moves no
       thread's index, takes row 0. */
    int kb = t < n ? t : n;
    float best = -1;
    for (int i = t; i < n; i += nt) {
      device float *x = v + 2 * (ulong(i) * n + j);
      x[0] /= nrm;
      x[1] /= nrm;
      const float m2 = x[0] * x[0] + x[1] * x[1];
      if (m2 > best) best = m2, kb = i;
    }
    kb = bargmax(g, best, kb, sh, si);
    device float *xk = v + 2 * (ulong(kb) * n + j);
    const float am = hypot_(xk[0], xk[1]);
    const cf ph = C(xk[0] / am, -xk[1] / am);
    barrier();
    /* The rotation rounds each magnitude: among elements of equal
       magnitude, one rotated may pass am by a few roundings, so the real
       element takes the largest, a change within those roundings. */
    float top = am;
    for (int i = t; i < n; i += nt) {
      device float *x = v + 2 * (ulong(i) * n + j);
      const cf c = C(x[0], x[1]) * ph;
      x[0] = c.re;
      /* A real value's vector is real: +0 imaginary parts. */
      x[1] = i == kb || (!cplx && !pair) ? 0.0f : c.im;
      if (i != kb) top = fmax_(top, hypot_(x[0], x[1]));
    }
    top = bmax(g, top, sh);
    if (t == 0) xk[0] = top;
    barrier();
    /* A real pair's second column is the first's conjugate. */
    if (pair)
      for (int i = t; i < n; i += nt) {
        device float *x = v + 2 * (ulong(i) * n + j);
        x[2] = x[0];
        x[3] = -x[1];
      }
  }
}

#undef KEXSH
#undef MS_NMIN
#undef MS_NSR
#undef MS_NWR
#undef MS_NWMAX
#undef MS_KDU
#undef MS_NIBBLE
#undef MS_KEXNW
#undef MS_KEXSH
#undef E1

} // namespace sp

#endif
