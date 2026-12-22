/*---------------------------------------------------------------------------
   Copyright (c) 2026 The Raven authors. All rights reserved.
   SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*/

/* Block-wide helpers shared by the one-block-per-matrix routines: fixed-
   tree reductions, the 2-norm, Householder reflectors and their
   application, as LAPACK's xNRM2, xLARFG and xLARF. Every thread of the
   block calls each helper with the same arguments; matrices are
   column-major, element (i, j) at x[i + j·n]. */

#ifndef NX_GPU_SP_BLOCK_H
#define NX_GPU_SP_BLOCK_H

#include "sp_common.h"

#ifndef M
#define M(x, i, j) (x)[(size_t)(i) + (size_t)(j) * n]
#endif

/* A warp's sum of [x], by one tree: lane l adds lane l + o's, o from 16
   down to 1, and every lane takes lane 0's. */
template <class R> D R warp_sum(R x) {
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) x += lane_down(x, o);
  return lane_first(x);
}
template <class R> D cx<R> warp_sum(cx<R> x) {
  return {warp_sum(x.re), warp_sum(x.im)};
}

/* Block reductions, every thread getting the result; nthr() is a power
   of two from 32 to 1024, and [sh] holds nthr() / 32 values. A sum is
   each warp's tree, then one tree of the warps' sums. */
template <class T> D T bsum(T x, T *sh) {
  x = warp_sum(x);
  barrier();
  if (tid() % 32 == 0) sh[tid() / 32] = x;
  barrier();
  return warp_sum(tid() % 32 < nthr() / 32 ? sh[tid() % 32] : T{});
}
/* A maximum takes any order: a warp's by shuffles, then the warps' by
   names.h's warps_max. */
template <class R> D R bmax(R x, R *sh) {
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) x = fmax(x, lane_down(x, o));
  barrier();
  if (tid() % 32 == 0) sh[tid() / 32] = x;
  barrier();
  return warps_max(sh);
}
/* The first index of the largest value; [x] is -1 where a thread has
   none. */
template <class R> D int bargmax(R x, int i, R *sh, int *si) {
  const int t = tid();
  barrier();
  sh[t] = x;
  si[t] = i;
  barrier();
  #pragma unroll 1
  for (int s = nthr() / 2; s > 0; s >>= 1) {
    if (t < s && (sh[t + s] > sh[t] || (sh[t + s] == sh[t] && si[t + s] < si[t]))) {
      sh[t] = sh[t + s];
      si[t] = si[t + s];
    }
    barrier();
  }
  return si[0];
}

/* The threads that work on one matrix, a value of one of two types:
   grp_block, the block, whose reductions take the start of dynamic
   shared memory, nthr() words of R and then of int; grp_lanes, an
   aligned group of [w] lanes of a warp, w a power of two, which waits and
   reduces alone, so that the groups of a warp may diverge. glane and
   gsize give a thread's index in its group and the group's threads,
   unsigned as tid() and nthr() are; the reductions take the block's
   trees, every member getting the result. */
struct grp_block {
  static constexpr bool whole = true;
};
struct grp_lanes {
  static constexpr bool whole = false;
  int w;
};
D unsigned glane(grp_block) { return tid(); }
D unsigned glane(grp_lanes g) { return tid() & (g.w - 1); }
D unsigned gsize(grp_block) { return nthr(); }
D unsigned gsize(grp_lanes g) { return g.w; }
D void gsync(grp_block) { barrier(); }
D void gsync(grp_lanes g) { lanes_sync(g.w); }

template <class R> D R *grp_sh() {
  extern SHARED __attribute__((aligned(16))) unsigned char smem[];
  return (R *)smem;
}
template <class R> D R bsum(grp_block, R x) { return bsum(x, grp_sh<R>()); }
template <class R> D R bmax(grp_block, R x) { return bmax(x, grp_sh<R>()); }
template <class R> D int bargmax(grp_block, R x, int i) {
  R *sh = grp_sh<R>();
  return bargmax(x, i, sh, (int *)(sh + nthr()));
}

/* Lanes' trees: lane l takes lane l + o's, o from w / 2 down to 1, and
   every lane takes the first's. */
template <class R> D R bsum(grp_lanes g, R x) {
  #pragma unroll 1
  for (int o = g.w / 2; o > 0; o >>= 1) x += lanes_down(x, o, g.w);
  return lanes_lead(x, g.w);
}
template <class R> D R bmax(grp_lanes g, R x) {
  #pragma unroll 1
  for (int o = g.w / 2; o > 0; o >>= 1) x = fmax(x, lanes_down(x, o, g.w));
  return lanes_lead(x, g.w);
}
template <class R> D int bargmax(grp_lanes g, R x, int i) {
  #pragma unroll 1
  for (int o = g.w / 2; o > 0; o >>= 1) {
    const R y = lanes_down(x, o, g.w);
    const int j = lanes_down(i, o, g.w);
    if (y > x || (y == x && j < i)) x = y, i = j;
  }
  return lanes_lead(i, g.w);
}

template <class R> D R safmin() { return lim<R>::tiny() / lim<R>::eps(); }

/* sqrt(a² + b² + c²), scaled (xLAPY3). */
template <class R> D R lapy3(R a, R b, R c) {
  R xa = fabs(a), xb = fabs(b), xc = fabs(c);
  R w = fmax(xa, fmax(xb, xc));
  if (w == 0 || w != w) return xa + xb + xc;
  xa /= w, xb /= w, xc /= w;
  return w * sqrt(xa * xa + xb * xb + xc * xc);
}

/* The 2-norm of the [len] elements at [x], [s] apart: the sum of
   squares, or scaled by the largest part where that sum leaves the safe
   range. */
template <class G, class T>
NOINLINE typename real_of<T>::R bnorm(G gp,
                                      const T *x, int64_t len, size_t s) {
  typedef typename real_of<T>::R R;
  R q = 0;
  #pragma unroll 1
  for (int64_t i = glane(gp); i < len; i += gsize(gp)) q += abs2(x[i * s]);
  q = bsum(gp, q);
  const R sm = safmin<R>();
  if ((q >= sm && q <= 1 / sm) || q != q) return sqrt(q);
  R big = 0;
  #pragma unroll 1
  for (int64_t i = glane(gp); i < len; i += gsize(gp))
    big = fmax(big, fmax(fabs(re(x[i * s])), fabs(im(x[i * s]))));
  big = bmax(gp, big);
  if (big == 0) return sqrt(q);
  R t = 0;
  #pragma unroll 1
  for (int64_t i = glane(gp); i < len; i += gsize(gp))
    t += abs2(x[i * s] / elt<T>(big));
  return big * sqrt(bsum(gp, t));
}

/* The reflector H = I − τ v vᴴ with Hᴴ [α; x] = [β; 0], β real (xLARFG):
   v = [1; x'], x' over the [len] elements at [x], [s] apart, β over
   [*alpha] (written by thread 0, after a barrier). Returns τ. */
template <class G, class T>
NOINLINE T reflector(G gp, T *alpha, T *x,
                     int64_t len, size_t s) {
  typedef typename real_of<T>::R R;
  const R sm = safmin<R>();
  R xnorm = bnorm(gp, x, len, s);
  T a0 = *alpha;
  R ar = re(a0), ai = im(a0);
  if (xnorm == 0 && ai == 0) return elt<T>((R)0);
  R beta = ar >= 0 ? -lapy3(ar, ai, xnorm) : lapy3(ar, ai, xnorm);
  int knt = 0;
  if (fabs(beta) < sm) {
    do {
      knt++;
      gsync(gp);
      #pragma unroll 1
      for (int64_t i = glane(gp); i < len; i += gsize(gp))
        x[i * s] = x[i * s] * elt<T>(1 / sm);
      beta *= 1 / sm;
      ar *= 1 / sm;
      ai *= 1 / sm;
    } while (fabs(beta) < sm && knt < 20);
    xnorm = bnorm(gp, x, len, s);
    R an = lapy3(ar, ai, xnorm);
    beta = ar >= 0 ? -an : an;
  }
  T tau = elt<T>((beta - ar) / beta, -(ai / beta));
  T sc = elt<T>(ar - beta, ai);
  gsync(gp);
  #pragma unroll 1
  for (int64_t i = glane(gp); i < len; i += gsize(gp))
    x[i * s] = cdiv(x[i * s], sc);
  #pragma unroll 1
  for (int j = 0; j < knt; j++) beta *= sm;
  gsync(gp);
  if (glane(gp) == 0) *alpha = elt<T>(beta);
  gsync(gp);
  return tau;
}

/* A reflector made by blocks (eigh's td_col, svd's bd_col and bd_row):
   each block of a column's elements x writes TP sums, [0] Σ |x|² over
   2^(2 e_k), [1] e_k, the exponent of its largest part (−∞ for none),
   then products Σ y x over 2^e_k; the last block to finish combines
   them. */

/* The lanes a sum over [nk] blocks takes: nk's power of two, at most a
   warp. */
D int sp_width(int nk) {
  int w = 1;
  #pragma unroll 1
  while (w < nk && w < 32) w <<= 1;
  return w;
}

/* The sums at slot [slot] of the [nk] blocks at [pk], [tp] apart, each
   over 2^(m e_k), over 2^(m e), e the largest e_k but at least the least
   normal number's. Each aligned group of sp_width(nk) lanes takes one,
   every lane of it alike: a lane's blocks in order, then one tree. */
template <class T>
D T sp_sum(const T *pk, int nk, int tp, int slot, int m, int &e) {
  typedef typename real_of<T>::R R;
  const int w = sp_width(nk), l = tid() % w;
  R x = (R)ilogb(lim<R>::tiny());
  #pragma unroll 1
  for (int k = l; k < nk; k += w) x = fmax(x, re(pk[(size_t)k * tp + 1]));
  #pragma unroll 1
  for (int o = w / 2; o > 0; o >>= 1) x = fmax(x, lane_down(x, o));
  e = (int)lane_lead(x, w);
  T z = elt<T>((R)0);
  #pragma unroll 1
  for (int k = l; k < nk; k += w) {
    const R ek = re(pk[(size_t)k * tp + 1]);
    if (ek > -(R)INFINITY) z += scaled(pk[(size_t)k * tp + slot], m * ((int)ek - e));
  }
  R zr = re(z), zi = im(z);
  #pragma unroll 1
  for (int o = w / 2; o > 0; o >>= 1) {
    zr += lane_down(zr, o);
    if (real_of<T>::cplx) zi += lane_down(zi, o);
  }
  return elt<T>(lane_lead(zr, w), real_of<T>::cplx ? lane_lead(zi, w) : (R)0);
}

/* f(v, z) at one lane for each v in [0, n), z the sum at slot(v) over 2^e
   (sp_sum, m 1), a block's warps alike: 32 / sp_width(nk) sums a warp. */
template <class T, class S, class F>
D void sp_sums(const T *pk, int nk, int tp, int n, S slot, F f) {
  const int w = sp_width(nk), g = 32 / w, lane = tid() % 32;
  #pragma unroll 1
  for (int v0 = tid() / 32 * g; v0 < n; v0 += nthr() / 32 * g) {
    const int v = v0 + lane / w;
    int e;
    const T z = sp_sum(pk, nk, tp, slot(v < n ? v : n - 1), 1, e);
    if (v < n && lane % w == 0) f(v, z);
  }
}

/* The reflector H = I − τ v vᴴ with Hᴴ [α; x] = [β; 0] (xLARFG), v =
   [1; (x p) s], from the blocks' sums: ‖x‖ = 2^e √(Σ_k 2^2(e_k − e) q_k).
   β below safmin takes one scaling of x and α by p = 1 / safmin, which
   leaves it normal: β is at least the least subnormal number. ‖x p‖ is
   then taken at the scaled exponent: ‖x‖ may be subnormal and have lost
   the bits H's unitarity rests on. */
template <class T> struct sp_refl {
  typedef typename real_of<T>::R R;
  T tau, s;
  R p, beta;
  int e;
  /* v's element past its first, from x's. */
  D T v(T x) const { return (x * p) * s; }
  /* Σ y v over v's elements past its first, from z = Σ y x 2^−e. */
  D T of(T z) const { return scaled(z * s, e); }
};
template <class T>
D sp_refl<T> sp_reflector(T alpha, const T *pk, int nk, int tp) {
  typedef typename real_of<T>::R R;
  const R sm = safmin<R>();
  sp_refl<T> h = {elt<T>((R)0), elt<T>((R)1), (R)1, re(alpha), 0};
  const R root = sqrt(re(sp_sum(pk, nk, tp, 0, 2, h.e)));
  R xnorm = ldexp(root, h.e);
  R ar = re(alpha), ai = im(alpha);
  if (xnorm == 0 && ai == 0) return h;
  R beta = ar >= 0 ? -lapy3(ar, ai, xnorm) : lapy3(ar, ai, xnorm);
  if (fabs(beta) < sm) {
    h.p = 1 / sm, h.e += ilogb(h.p), ar *= h.p, ai *= h.p;
    xnorm = ldexp(root, h.e);
    beta = ar >= 0 ? -lapy3(ar, ai, xnorm) : lapy3(ar, ai, xnorm);
  }
  h.tau = elt<T>((beta - ar) / beta, -(ai / beta));
  h.s = cdiv(elt<T>((R)1), elt<T>(ar - beta, ai));
  h.beta = beta / h.p;
  return h;
}

/* c ← (I − τ v vᴴ) c, c the [m] × [k] block at [c], columns [n] apart:
   each thread a column (xLARF from the left). */
template <class G, class T>
NOINLINE void larf_left(G gp, const T *v, T tau,
                        int m, int k, T *c, int n) {
  typedef typename real_of<T>::R R;
  if (tau == elt<T>((R)0)) return;
  gsync(gp);
  #pragma unroll 1
  for (int j = glane(gp); j < k; j += gsize(gp)) {
    T s = elt<T>((R)0);
    #pragma unroll 1
    for (int i = 0; i < m; i++) s += conj(v[i]) * M(c, i, j);
    s = tau * s;
    #pragma unroll 1
    for (int i = 0; i < m; i++) M(c, i, j) -= v[i] * s;
  }
  gsync(gp);
}

/* c ← c (I − τ v vᴴ), each thread a row (xLARF from the right). */
template <class G, class T>
NOINLINE void larf_right(G gp, const T *v, T tau,
                         int m, int k, T *c, int n) {
  typedef typename real_of<T>::R R;
  if (tau == elt<T>((R)0)) return;
  gsync(gp);
  #pragma unroll 1
  for (int i = glane(gp); i < m; i += gsize(gp)) {
    T s = elt<T>((R)0);
    #pragma unroll 1
    for (int j = 0; j < k; j++) s += M(c, i, j) * v[j];
    #pragma unroll 1
    for (int j = 0; j < k; j++) M(c, i, j) -= s * (tau * conj(v[j]));
  }
  gsync(gp);
}

/* T of the block reflector I − V T Vᴴ = H(0) ⋯ H(nbk − 1) (xLARFT,
   forward, columnwise) of [nb] matrices, from G = Vᴴ V, nbk × nbk:
   T(i, i) = τ_i, T(0:i, i) = −τ_i T(0:i, 0:i) G(0:i, i), T's rows
   NX_SP_TNB apart. [tm], [g] and [tau] are the first matrix's, each next
   one's [bytes] on. One block of at least [nbk] threads a matrix:
   eigh's and svd's panels alike. */
template <class T>
D void larft(T *tm, const T *g, const T *tau, int64_t nb, int nbk,
           size_t bytes) {
  typedef typename real_of<T>::R R;
  const size_t per = sp_per(bytes);
  #pragma unroll 1
  for (int64_t b = bid_x(); b < nb; b += ngx()) {
    T *t = (T *)((char *)tm + (size_t)b * per);
    const T *gb = (const T *)((const char *)g + (size_t)b * per);
    const T *taub = (const T *)((const char *)tau + (size_t)b * per);
    #pragma unroll 1
    for (int i = 0; i < nbk; i++) {
      int j = tid();
      T y = elt<T>((R)0);
      if (j < i) {
        #pragma unroll 1
        for (int p = j; p < i; p++) y += t[j * NX_SP_TNB + p] * gb[p * nbk + i];
        y = -(taub[i] * y);
      }
      barrier();
      if (j < i) t[j * NX_SP_TNB + i] = y;
      if (j == i) t[i * NX_SP_TNB + i] = taub[i];
      if (j > i && j < nbk) t[j * NX_SP_TNB + i] = elt<T>((R)0);
      barrier();
    }
  }
}

/* A staging's groups a matrix: a group its blocks of 32 [rows], at most
   NX_SP_GROUPS. A scan's group puts its share's largest magnitude in
   [pp], infinite where an element is not finite, and each group of the
   copy takes the largest of them all, so that every group finds the same
   flag and scale. */
D int stage_groups(int64_t rows) {
  const int64_t g = (rows + 31) / 32;
  return g < NX_SP_GROUPS ? (int)g : NX_SP_GROUPS;
}
template <class R> D R finite_abs(R x) { return x - x == 0 ? fabs(x) : (R)INFINITY; }
template <class R> D R stage_max(const R *pp, int groups, R *sh) {
  R big = 0;
  #pragma unroll 1
  for (int s = tid(); s < groups; s += nthr()) big = fmax(big, pp[s]);
  return bmax(big, sh);
}

#endif
