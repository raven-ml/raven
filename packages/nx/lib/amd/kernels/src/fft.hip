/*---------------------------------------------------------------------------
   Copyright (c) 2026 The Raven authors. All rights reserved.
   SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*/

/* Fourier transforms (kernels.h, Fourier transforms): fft runs every step
   of a transform, fft_real a long real line's split or pre-pass, one
   kernel of each per width.

   A launch of fft is one Stockham step: virtual line v is batch line
   l = v / M and butterfly b = v mod M; it loads the L points b + r M,
   twiddles point r by w_N^((b mod Ns) r N / (Ns L)), runs an L-point FFT
   in LDS (lib/gpu/fft.h, which nx.cuda shares) and stores output k at
   (b / Ns) Ns L + b mod Ns + k Ns. Outputs come in natural order, and a
   launch writes only points it read (the last step) or points of another
   buffer, so no group reads what another wrote.

   A group first copies the words its launch uses into LDS (stage) and
   reads them there: each crosses from the kernel arguments once a group,
   never in a loop. A group has NX_FFT_THREADS work-items, of which the
   step's g lines of tl take the first g tl; the others leave once the
   words are copied. */

#include "names.h"
#include "cx.h"

namespace nx_fft {

/* fft.h's division: x / d for x < 2^16 by d's word m (divide.h). */
D int quot(int x, uint64_t m) { return (int)NX_DIVIDE(x, m); }

/* fft.h's loads and stores of a real part, and its read of a table's
   index: plain accesses. */
D float ldgr(const float *p) { return *p; }
D double ldgr(const double *p) { return *p; }
D int32_t ldg(const int32_t *p) { return *p; }
D void gstr(float *p, float v) { *p = v; }
D void gstr(double *p, double v) { *p = v; }

/* fft.h's read of the plan's tables: the point itself, which a reference
   keeps a read of memory. */
template <class S> D const cx<S> &ldg(const cx<S> *p) { return *p; }

typedef float float2_ __attribute__((ext_vector_type(2)));
typedef double double2_ __attribute__((ext_vector_type(2)));

/* An operand's or a result's point, in one access where [pair]
   (fft.h's paired). */
DEVICE cx<float> gld(const cx<float> *p, bool pair) {
  if (pair) {
    const float2_ v = *(const float2_ *)p;
    return {v.x, v.y};
  }
  return {p->re, p->im};
}
DEVICE cx<double> gld(const cx<double> *p, bool pair) {
  if (pair) {
    const double2_ v = *(const double2_ *)p;
    return {v.x, v.y};
  }
  return {p->re, p->im};
}
/* The same for a launch that reads points it then writes: LDS aside,
   every load is coherent. */
template <class S> DEVICE cx<S> pld(const cx<S> *p, bool pair) { return gld(p, pair); }
DEVICE void gst(cx<float> *p, cx<float> v, bool pair) {
  if (pair)
    *(float2_ *)p = float2_{v.re, v.im};
  else {
    p->re = v.re;
    p->im = v.im;
  }
}
DEVICE void gst(cx<double> *p, cx<double> v, bool pair) {
  if (pair)
    *(double2_ *)p = double2_{v.re, v.im};
  else {
    p->re = v.re;
    p->im = v.im;
  }
}

#include "fft.h"

/* The layouts of a launch's sides, the source's from word [in] of the
   copied words [p] and the destination's after it, of one rank. */
struct sides {
  const int64_t *in, *out;
};

DEVICE sides sides_of(const int64_t *p, int in) {
  const int out =
      in + NX_LAYOUT_AXES + NX_LAYOUT_AXIS * wi(p, in + NX_LAYOUT_RANK);
  return {p + in, p + out};
}

/* A pass: radix r after ns points, q = l / r butterflies, twiddle step
   ts = l / (ns r), nsm ns's divisor word. */
struct fft_pass {
  int r, ns, q, ts;
  uint64_t nsm;
};

/* A step */

/* fft.h's view of a launch of fft: the words staged at [P], each read
   where used, as a word held in registers across the block loop
   spills. */
template <class S> struct step_view {
  const int64_t *P;
  sides sd;
  const void *src_, *plan;
  void *dst_;
  D int64_t nv() const { return wd(P, NX_FFT_NV); }
  D int64_t m() const { return wd(P, NX_FFT_M); }
  D int64_t ns() const { return wd(P, NX_FFT_NS); }
  D int64_t nsrc() const { return wd(P, NX_FFT_NSRC); }
  D int64_t limit() const { return wd(P, NX_FFT_LIMIT); }
  D int64_t gts() const { return wd(P, NX_FFT_GTS); }
  D int64_t nh() const { return wd(P, NX_FFT_NH); }
  D int64_t ps_in() const { return wd(P, NX_FFT_PS_IN); }
  D int64_t ps_out() const { return wd(P, NX_FFT_PS_OUT); }
  D int l() const { return wi(P, NX_FFT_L); }
  D int lld() const { return wi(P, NX_FFT_LLD); }
  D int lst() const { return wi(P, NX_FFT_LST); }
  D int lp() const { return wi(P, NX_FFT_LP); }
  D int g() const { return wi(P, NX_FFT_G); }
  D int tl() const { return wi(P, NX_FFT_TL); }
  D bool lf_ld() const { return wi(P, NX_FFT_LF_LD); }
  D bool lf_st() const { return wi(P, NX_FFT_LF_ST); }
  D int ld() const { return wi(P, NX_FFT_LD); }
  D int st() const { return wi(P, NX_FFT_ST); }
  D bool conj_in() const { return wi(P, NX_FFT_CONJ_IN); }
  D bool conj_out() const { return wi(P, NX_FFT_CONJ_OUT); }
  D bool chirp_in() const { return wi(P, NX_FFT_CHIRP_IN); }
  D int post() const { return wi(P, NX_FFT_POST); }
  D int np() const { return wi(P, NX_FFT_NP); }
  D int half() const { return wi(P, NX_FFT_HALF); }
  D int nops() const { return wi(P, NX_FFT_NOPS); }
  D int op(int o) const { return wi(P, NX_FFT_OP + o); }
  D int gshift() const { return wi(P, NX_FFT_GSHIFT); }
  D int g_bits() const { return wi(P, NX_FFT_G_BITS); }
  D int r_bits() const { return wi(P, NX_FFT_R_BITS); }
  D bool rader() const { return wi(P, NX_FFT_RADER); }
  /* Pass q, whose words follow the ops'. */
  D fft_pass pass(int q) const {
    const int at = NX_FFT_OP + nops() + q * NX_FFT_PASS_WORDS;
    return {wi(P, at + NX_FFT_PASS_R), wi(P, at + NX_FFT_PASS_NS), wi(P, at + NX_FFT_PASS_Q),
            wi(P, at + NX_FFT_PASS_TS), (uint64_t)wd(P, at + NX_FFT_PASS_NS_DIV)};
  }
  D const void *src() const { return src_; }
  D void *dst() const { return dst_; }
  D const cx<S> *tw() const { return table<cx<S>>(plan, wd(P, NX_FFT_TW)); }
  D const cx<S> *chirp() const { return table<cx<S>>(plan, wd(P, NX_FFT_CHIRP)); }
  D const cx<S> *bspec() const { return table<cx<S>>(plan, wd(P, NX_FFT_BSPEC)); }
  D const cx<S> *glo() const { return table<cx<S>>(plan, wd(P, NX_FFT_GLO)); }
  D const cx<S> *ghi() const { return table<cx<S>>(plan, wd(P, NX_FFT_GHI)); }
  D const cx<S> *rlo() const { return table<cx<S>>(plan, wd(P, NX_FFT_RLO)); }
  D const cx<S> *rhi() const { return table<cx<S>>(plan, wd(P, NX_FFT_RHI)); }
  D const int32_t *rlog() const { return table<int32_t>(plan, wd(P, NX_FFT_RLOG)); }
  /* Virtual line v: batch line l = v / M, butterfly b = v mod M. */
  D void place(int64_t v, int64_t &ain, int64_t &aout, int64_t &b, int64_t &bd, int64_t &bm) const {
    const bool small = wd(P, NX_FFT_SMALL);
    int64_t l = v;
    const int64_t bv = split(l, m(), (uint64_t)wd(P, NX_FFT_M_DIV), small);
    int64_t dv = bv;
    const int64_t mv = split(dv, ns(), (uint64_t)wd(P, NX_FFT_NS_DIV), small);
    ain = position(sd.in, l);
    aout = position(sd.out, l);
    b = bv;
    bd = dv;
    bm = mv;
  }
};

/* fft.h's view of a launch of fft_real. */
template <class S> struct real_view {
  const int64_t *P;
  sides sd;
  const void *src_, *plan;
  void *dst_;
  D int64_t h() const { return wd(P, NX_FFT_REAL_H); }
  D int64_t ps_in() const { return wd(P, NX_FFT_REAL_PS_IN); }
  D int64_t ps_out() const { return wd(P, NX_FFT_REAL_PS_OUT); }
  D int r_bits() const { return wi(P, NX_FFT_REAL_R_BITS); }
  D bool split() const { return wi(P, NX_FFT_REAL_SPLIT); }
  D const void *src() const { return src_; }
  D void *dst() const { return dst_; }
  D const cx<S> *rlo() const { return table<cx<S>>(plan, wd(P, NX_FFT_REAL_RLO)); }
  D const cx<S> *rhi() const { return table<cx<S>>(plan, wd(P, NX_FFT_REAL_RHI)); }
  D int64_t in_at(int64_t l) const { return position(sd.in, l); }
  D int64_t out_at(int64_t l) const { return position(sd.out, l); }
};

/* A group copies its words into LDS; its work-items past the step's g
   lines of tl leave. */
template <class S> DEVICE void step(void) {
  static SHARED int64_t P[NX_FFT_WORDS];
  extern SHARED __attribute__((aligned(16))) unsigned char smem[];
  stage(P, (int)words()[NX_FFT_USED], NX_FFT_THREADS);
  const step_view<S> w{P, sides_of(P, NX_FFT_OP + wi(P, NX_FFT_NOPS) + wi(P, NX_FFT_NP) * NX_FFT_PASS_WORDS),
                       address<const void>(NX_FFT_SRC), address<const void>(NX_FFT_PLAN), address<void>(NX_FFT_DST)};
  const int t = (int)item();
  if (t >= w.g() * w.tl()) return;
  fft_step<S>(w, smem, t, group_x(), wd(P, NX_FFT_GROUPS));
}

/* Pair k < h/2 + 1 of line l, for every pair of the launch. */
template <class S> DEVICE void real_step(void) {
  static SHARED int64_t P[NX_FFT_REAL_WORDS];
  stage(P, (int)words()[NX_FFT_REAL_USED], NX_FFT_REAL_THREADS);
  const real_view<S> w{P, sides_of(P, NX_FFT_REAL_IN), address<const void>(NX_FFT_REAL_SRC),
                       address<const void>(NX_FFT_REAL_PLAN), address<void>(NX_FFT_REAL_DST)};
  const int64_t pairs = wd(P, NX_FFT_REAL_PAIRS), items = wd(P, NX_FFT_REAL_NL) * pairs;
  const uint64_t pairs_div = (uint64_t)wd(P, NX_FFT_REAL_PAIRS_DIV);
  const bool small = wd(P, NX_FFT_REAL_SMALL);
  const bool pin = paired<S>(w.src()), pout = paired<S>(w.dst());
  const int64_t stride = wd(P, NX_FFT_REAL_GROUPS) * NX_FFT_REAL_THREADS;
  for (int64_t e = (int64_t)group_x() * NX_FFT_REAL_THREADS + item(); e < items; e += stride) {
    int64_t l = e;
    const int64_t k = split(l, pairs, pairs_div, small);
    real_pair<S>(w, l, k, pin, pout);
  }
}

} // namespace nx_fft

KERNEL SIZED(NX_FFT_THREADS) void fft_f32(Words<NX_FFT_WORDS>) {
  nx_fft::step<float>();
}
KERNEL SIZED(NX_FFT_THREADS) void fft_f64(Words<NX_FFT_WORDS>) {
  nx_fft::step<double>();
}
KERNEL SIZED(NX_FFT_REAL_THREADS) void fft_real_f32(Words<NX_FFT_REAL_WORDS>) {
  nx_fft::real_step<float>();
}
KERNEL SIZED(NX_FFT_REAL_THREADS) void fft_real_f64(Words<NX_FFT_REAL_WORDS>) {
  nx_fft::real_step<double>();
}
