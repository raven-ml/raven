/*---------------------------------------------------------------------------
   Copyright (c) 2026 The Raven authors. All rights reserved.
   SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*/

/* What the spectral kernels share beyond cx.h's numbers: each real
   format's constants, a compensated sum of squares and the scaling of a
   matrix into range. They compute in four formats: float, double and
   their complex numbers. nx.cuda and nx.amd compile these files alike,
   each with its own names.h: a thread's place, a barrier, how a step
   reads its words.

   Matrices are row-major, element (i, j) of an r × c matrix at
   x[i·c + j], one after another along the batch. A kernel specialises by
   format alone: T is the element, R its real part. */

#ifndef NX_GPU_SP_COMMON_H
#define NX_GPU_SP_COMMON_H

#include "names.h"
#include "cx.h"

/* The unit roundoff, the least normal number, the least positive
   subnormal. */
template <class R> struct lim;
template <> struct lim<float> {
  static D float eps() { return FLT_EPSILON / 2; }
  static D float tiny() { return FLT_MIN; }
  static D float eta() { return 1.40129846e-45f; }
};
template <> struct lim<double> {
  static D double eps() { return DBL_EPSILON / 2; }
  static D double tiny() { return DBL_MIN; }
  static D double eta() { return 4.9406564584124654e-324; }
};

/* A sum of squares that carries its rounding errors along: Neumaier's
   compensated sum, each square's own error taken exactly by a fused
   multiply-add. Within a few u of the exact sum whatever the count. A
   plain running sum loses every term below half its last bit, so it
   comes out low, and a vector divided by its root comes out long. */
template <class R> struct sumsq {
  R s = 0, c = 0;
  D void add(R t) {
    R y = s + t;
    c += fabs(s) >= fabs(t) ? (s - y) + t : (t - y) + s;
    s = y;
  }
  D void sq(R x) {
    R p = x * x;
    add(p);
    c += fma(x, x, -p);
  }
  D void sq(cx<R> x) { sq(x.re), sq(x.im); }
  D R get() const { return s + c; }
};

/* The exponent e whose 2^e brings [big], a matrix's largest magnitude,
   into [1, 2) where it lies outside [lo, hi], 0 where it lies inside or
   is 0. Scaling by ldexp is exact both ways for every element that stays
   normal. */
template <class R> D int scale_exp(R big, R lo, R hi) {
  if (big == 0 || (big >= lo && big <= hi)) return 0;
  return -ilogb(big);
}
template <class R> D R scaled(R x, int e) { return ldexp(x, e); }
template <class R> D cx<R> scaled(cx<R> x, int e) {
  return {ldexp(x.re, e), ldexp(x.im, e)};
}

#endif
