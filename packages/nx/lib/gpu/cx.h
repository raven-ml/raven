/*---------------------------------------------------------------------------
   Copyright (c) 2026 The Raven authors. All rights reserved.
   SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*/

/* Complex numbers for the GPU libraries' shared device code: the
   factorisations, the Fourier transforms and the spectral routines. Each
   file that uses it includes it at file scope, before its namespace, so
   that one type serves all three. Every operation is unfused: a fused
   product is written as fma_ where it is meant. */

#ifndef NX_GPU_CX_H
#define NX_GPU_CX_H

#include "names.h"

/* A complex number. On nx.amd its copies copy its parts, never its bytes:
   a copy of bytes through a generic address keeps a local in scratch. */
template <class R> struct cx {
  R re, im;
#ifndef __CUDACC__
  cx() = default;
  D constexpr cx(R r, R i) : re(r), im(i) {}
  D constexpr cx(const cx &o) : re(o.re), im(o.im) {}
  D cx &operator=(const cx &o) {
    re = o.re;
    im = o.im;
    return *this;
  }
#endif
};
typedef cx<float> cf;
typedef cx<double> cd;

template <class T> struct real_of {
  typedef T R;
  static const bool cplx = false;
};
template <class Q> struct real_of<cx<Q>> {
  typedef Q R;
  static const bool cplx = true;
};

/* Scalars. A real T reads as a complex one of zero imaginary part. */
template <class R> D R re(R x) { return x; }
template <class R> D R re(cx<R> x) { return x.re; }
template <class R> D R im(R) { return 0; }
template <class R> D R im(cx<R> x) { return x.im; }
template <class R> D R conj(R x) { return x; }
template <class R> D cx<R> conj(cx<R> x) { return {x.re, -x.im}; }
template <class R> D R abs2(R x) { return x * x; }
template <class R> D R abs2(cx<R> x) { return x.re * x.re + x.im * x.im; }
template <class R> D R mag(R x) { return fabs(x); }
template <class R> D R mag(cx<R> x) { return hypot(x.re, x.im); }
/* |re| + |im|, LAPACK's cheap magnitude. */
template <class R> D R mag1(R x) { return fabs(x); }
template <class R> D R mag1(cx<R> x) { return fabs(x.re) + fabs(x.im); }
template <class R> D cx<R> operator+(cx<R> a, cx<R> b) {
  return {a.re + b.re, a.im + b.im};
}
template <class R> D cx<R> operator-(cx<R> a, cx<R> b) {
  return {a.re - b.re, a.im - b.im};
}
template <class R> D cx<R> operator-(cx<R> a) { return {-a.re, -a.im}; }
template <class R> D cx<R> operator*(cx<R> a, cx<R> b) {
  return {a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re};
}
template <class R> D cx<R> operator*(R s, cx<R> a) {
  return {s * a.re, s * a.im};
}
template <class R> D cx<R> operator*(cx<R> a, R s) {
  return {s * a.re, s * a.im};
}
template <class R> D cx<R> operator/(cx<R> a, R s) {
  return {a.re / s, a.im / s};
}
template <class R> D cx<R> &operator+=(cx<R> &a, cx<R> b) {
  return a = a + b;
}
template <class R> D cx<R> &operator-=(cx<R> &a, cx<R> b) {
  return a = a - b;
}
template <class R> D bool operator==(cx<R> a, cx<R> b) {
  return a.re == b.re && a.im == b.im;
}
template <class R> D bool operator!=(cx<R> a, cx<R> b) { return !(a == b); }

/* a / b by Smith's algorithm, which overflows only where the quotient
   does. */
template <class R> D R cdiv(R a, R b) { return a / b; }
template <class R> D cx<R> cdiv(cx<R> a, cx<R> b) {
  if (fabs(b.re) >= fabs(b.im)) {
    R r = b.im / b.re, d = b.re + b.im * r;
    return {(a.re + a.im * r) / d, (a.im - a.re * r) / d};
  }
  R r = b.re / b.im, d = b.re * r + b.im;
  return {(a.re * r + a.im) / d, (a.im * r - a.re) / d};
}
template <class R> D cx<R> cdiv(cx<R> a, R b) { return a / b; }
template <class R> D cx<R> operator/(cx<R> a, cx<R> b) { return cdiv(a, b); }

/* The element of real part [r] and imaginary part [i], [i] dropped on a
   real T. */
template <class T> struct mk {
  template <class R> static D T of(R r, R) { return r; }
};
template <class Q> struct mk<cx<Q>> {
  template <class R> static D cx<Q> of(R r, R i) { return {(Q)r, (Q)i}; }
};
template <class T, class R> D T elt(R r, R i = 0) { return mk<T>::of(r, i); }

#endif /* NX_GPU_CX_H */
