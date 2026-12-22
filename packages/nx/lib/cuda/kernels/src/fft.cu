/*---------------------------------------------------------------------------
   Copyright (c) 2026 The Raven authors. All rights reserved.
   SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*/

/* Fourier transforms (kernels.h, Fourier transforms): fft runs every step
   of a transform, fft_real a long real line's split or pre-pass, one
   instance of each per width. Part of kernels.cu's translation unit.

   A launch of fft is one Stockham step: virtual line v is batch line
   l = v / M and butterfly b = v mod M; it loads the L points b + r M,
   twiddles point r by w_N^((b mod Ns) r N / (Ns L)), runs an L-point FFT
   in shared memory (lib/gpu/fft.h, which nx.amd shares) and stores output
   k at (b / Ns) Ns L + b mod Ns + k Ns. Outputs come in natural order,
   and a launch writes only points it read (the last step) or points of
   another buffer, so no group reads what another wrote. */

#ifndef NX_CUDA_FFT_CU
#define NX_CUDA_FFT_CU

#include "names.h"
#include "cx.h"

namespace nx_fft {

/* fft.h's division: x / d for x, d < 2^16, m = floor(2^32 / d) + 1, or
   m = 0 for d = 1. */
D int quot(int x, uint64_t m) { return m ? (int)__umulhi((uint32_t)x, (uint32_t)m) : x; }

/* Loads through the non-coherent path, so that they run ahead of shared
   memory's writes, and stores past L1: a real part's and a table's
   index, then a table's point and an operand's or a result's, which
   fft.h reads and writes. */
D float ldgr(const float *p) { return __ldg(p); }
D double ldgr(const double *p) { return __ldg(p); }
D int32_t ldg(const int32_t *p) { return __ldg(p); }
D void gstr(float *p, float v) { __stcg(p, v); }
D void gstr(double *p, double v) { __stcg(p, v); }

D cx<float> ldg(const cx<float> *p) {
  float2 v = __ldg((const float2 *)p);
  return {v.x, v.y};
}
D cx<double> ldg(const cx<double> *p) {
  double2 v = __ldg((const double2 *)p);
  return {v.x, v.y};
}

/* An operand's or a result's point, in one access where [pair]
   (fft.h's paired). */
template <class S> D cx<S> gld(const cx<S> *p, bool pair) {
  if (pair) return ldg(p);
  return {__ldg(&p->re), __ldg(&p->im)};
}
/* The same through the coherent path, for a launch that reads points it
   then writes. */
D cx<float> pld(const cx<float> *p, bool pair) {
  if (pair) {
    float2 v = *(const float2 *)p;
    return {v.x, v.y};
  }
  return {p->re, p->im};
}
D cx<double> pld(const cx<double> *p, bool pair) {
  if (pair) {
    double2 v = *(const double2 *)p;
    return {v.x, v.y};
  }
  return {p->re, p->im};
}
D void gst(cx<float> *p, cx<float> v, bool pair) {
  if (pair)
    __stcg((float2 *)p, make_float2(v.re, v.im));
  else {
    __stcg(&p->re, v.re);
    __stcg(&p->im, v.im);
  }
}
D void gst(cx<double> *p, cx<double> v, bool pair) {
  if (pair)
    __stcg((double2 *)p, make_double2(v.re, v.im));
  else {
    __stcg(&p->re, v.re);
    __stcg(&p->im, v.im);
  }
}

#include "fft.h"

/* a / b for a, b >= 0, out of line: one copy of the 64-bit division. */
NOINLINE int64_t div64(int64_t a, int64_t b) { return (int64_t)((uint64_t)a / (uint64_t)b); }

/* Line l's first element on side s. */
D int64_t side_at(const fft_side &s, int64_t l) {
  int64_t at = s.off;
  for (int d = s.rank - 1; d >= 0; d--) {
    int64_t q = div64(l, s.dim[d]);
    at += (l - q * s.dim[d]) * s.str[d];
    l = q;
  }
  return at;
}

/* A step */

/* fft.h's view of a launch of fft: its parameters, read where used, so
   that no register holds them across the step. */
template <class S> struct step_view {
  const fft_params &P;
  D int64_t nv() const { return P.nv; }
  D int64_t m() const { return P.m; }
  D int64_t ns() const { return P.ns; }
  D int64_t nsrc() const { return P.nsrc; }
  D int64_t limit() const { return P.limit; }
  D int64_t gts() const { return P.gts; }
  D int64_t nh() const { return P.nh; }
  D int64_t ps_in() const { return P.in.ps; }
  D int64_t ps_out() const { return P.out.ps; }
  D int l() const { return P.l; }
  D int lld() const { return P.lld; }
  D int lst() const { return P.lst; }
  D int lp() const { return P.lp; }
  D int g() const { return P.g; }
  D int tl() const { return P.tl; }
  D bool lf_ld() const { return P.lf_ld; }
  D bool lf_st() const { return P.lf_st; }
  D int ld() const { return P.ld; }
  D int st() const { return P.st; }
  D bool conj_in() const { return P.conj_in; }
  D bool conj_out() const { return P.conj_out; }
  D bool chirp_in() const { return P.chirp_in; }
  D int post() const { return P.post; }
  D int np() const { return P.np; }
  D int half() const { return P.half; }
  D int nops() const { return P.nops; }
  D int op(int o) const { return P.ops[o]; }
  D int gshift() const { return P.gshift; }
  D int g_bits() const { return P.g_bits; }
  D int r_bits() const { return P.r_bits; }
  D bool rader() const { return P.rader; }
  D const fft_pass &pass(int q) const { return P.pass[q]; }
  D const void *src() const { return P.in.ptr; }
  D void *dst() const { return P.out.ptr; }
  D const cx<S> *tw() const { return table<cx<S>>(P.plan, P.tw); }
  D const cx<S> *chirp() const { return table<cx<S>>(P.plan, P.chirp); }
  D const cx<S> *bspec() const { return table<cx<S>>(P.plan, P.bspec); }
  D const cx<S> *glo() const { return table<cx<S>>(P.plan, P.glo); }
  D const cx<S> *ghi() const { return table<cx<S>>(P.plan, P.ghi); }
  D const cx<S> *rlo() const { return table<cx<S>>(P.plan, P.rlo); }
  D const cx<S> *rhi() const { return table<cx<S>>(P.plan, P.rhi); }
  D const int32_t *rlog() const { return table<int32_t>(P.plan, P.rlog); }
  /* Virtual line v: batch line l = v / M, butterfly b = v mod M. */
  D void place(int64_t v, int64_t &ain, int64_t &aout, int64_t &b, int64_t &bd, int64_t &bm) const {
    const int64_t l = div64(v, P.m);
    b = v - l * P.m;
    bd = div64(b, P.ns);
    bm = b - bd * P.ns;
    ain = side_at(P.in, l);
    aout = side_at(P.out, l);
  }
};

/* fft.h's view of a launch of fft_real. */
template <class S> struct real_view {
  const fft_real_params &P;
  D int64_t h() const { return P.h; }
  D int64_t ps_in() const { return P.in.ps; }
  D int64_t ps_out() const { return P.out.ps; }
  D int r_bits() const { return P.r_bits; }
  D bool split() const { return P.split; }
  D const void *src() const { return P.in.ptr; }
  D void *dst() const { return P.out.ptr; }
  D const cx<S> *rlo() const { return table<cx<S>>(P.plan, P.rlo); }
  D const cx<S> *rhi() const { return table<cx<S>>(P.plan, P.rhi); }
  D int64_t in_at(int64_t l) const { return side_at(P.in, l); }
  D int64_t out_at(int64_t l) const { return side_at(P.out, l); }
};

template <class S> D void fft_body(const fft_params &P) {
  extern __shared__ __align__(16) unsigned char smem[];
  fft_step<S>(step_view<S>{P}, smem, threadIdx.x, blockIdx.x, gridDim.x);
}

/* Pair k < h/2 + 1 of line l, for every pair of the launch. */
template <class S> D void real_body(const fft_real_params &P) {
  const real_view<S> w{P};
  const int64_t pairs = P.h / 2 + 1, items = P.nl * pairs;
  const bool pin = paired<S>(P.in.ptr), pout = paired<S>(P.out.ptr);
  for (int64_t e = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; e < items; e += (int64_t)gridDim.x * blockDim.x) {
    const int64_t l = div64(e, pairs);
    real_pair<S>(w, l, e - l * pairs, pin, pout);
  }
}
} // namespace nx_fft

/* Each family's definition of its rows of NX_CUDA_KERNELS. A step's group
   has at most NX_FFT_THREADS threads, and an SM holds one at least. */
#define FFT_TYPE_f32 float
#define FFT_TYPE_f64 double
#define FFT(name, p)                                                           \
  extern "C" __global__ void __launch_bounds__(NX_FFT_THREADS, 1)              \
      name(const __grid_constant__ fft_params P) {                             \
    nx_fft::fft_body<FFT_TYPE_##p>(P);                                         \
  }
#define FFT_REAL(name, p)                                                      \
  extern "C" __global__ void name(const __grid_constant__ fft_real_params P) { \
    nx_fft::real_body<FFT_TYPE_##p>(P);                                        \
  }

#endif
