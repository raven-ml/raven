/*---------------------------------------------------------------------------
   Copyright (c) 2026 The Raven authors. All rights reserved.
   SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*/

/* The Fourier transforms, nx.cuda's and nx.amd's alike: complex
   numbers, the butterflies, the twiddles, the inner FFT's passes in
   shared memory, a real line's split and pre-pass, and a launch's step
   from the library's view of its words. Each library includes it inside
   its namespace, after its names.h and its definitions of quot, x / d
   for x < 2^16 by d's word m, of ldgr and gstr, a real part's load and
   store, and of ldg of a table's index. After it the library defines ldg
   of a point of the plan's tables (through the non-coherent path where
   it has one) and the point accesses gld, gst and pld.

   The inner FFT holds a thread's butterflies (at most 16 complex64 or 8
   complex128 points) in one register array that every radix shares, with
   the barrier between a pass's reads and writes in the dispatcher, so the
   radices take one register allocation. Shared memory is padded one slot
   in 16 (8), so strides of 2 to 16 points fall on distinct banks. Each
   product by an irrational constant fuses into the addition after it, an
   explicit fma, since the units compile without contraction; fft.ml's
   comments derive each butterfly's error from these operations. */

#ifndef NX_GPU_FFT_H
#define NX_GPU_FFT_H

/* Complex arithmetic */

template <class S> struct cx {
  S r, i;
};

template <class S> D cx<S> cadd(cx<S> a, cx<S> b) {
  return {a.r + b.r, a.i + b.i};
}
template <class S> D cx<S> csub(cx<S> a, cx<S> b) {
  return {a.r - b.r, a.i - b.i};
}
template <class S> D cx<S> cconj(cx<S> a) { return {a.r, -a.i}; }

/* a w: two products and two fused multiply-adds. */
template <class S> D cx<S> cmul(cx<S> a, cx<S> w) {
  return {fma_(a.r, w.r, -(a.i * w.i)), fma_(a.r, w.i, a.i * w.r)};
}

/* Butterflies: forward DFTs of 2, 3, 4, 5, 7, 8 and 16 points in natural
   order, in place. */

template <class S>
D void dft4(cx<S> &a0, cx<S> &a1, cx<S> &a2, cx<S> &a3) {
  cx<S> t0 = cadd(a0, a2), t1 = csub(a0, a2), t2 = cadd(a1, a3),
        t3 = csub(a1, a3);
  a0 = cadd(t0, t2);
  a2 = csub(t0, t2);
  /* -i t3 = (t3.i, -t3.r) */
  a1 = {t1.r + t3.i, t1.i - t3.r};
  a3 = {t1.r - t3.i, t1.i + t3.r};
}

template <class S, int R> struct dft;

template <class S> struct dft<S, 2> {
  static D void run(cx<S> *v) {
    cx<S> a = v[0], b = v[1];
    v[0] = cadd(a, b);
    v[1] = csub(a, b);
  }
};

template <class S> struct dft<S, 4> {
  static D void run(cx<S> *v) { dft4(v[0], v[1], v[2], v[3]); }
};

/* DFT8: radix 2 across stride 4, then DFT4 of the sums and of the
   differences times w8^k, w8 = (1 - i)/sqrt 2, the products by 1/sqrt 2
   fused into the odd outputs. */
template <class S> struct dft<S, 8> {
  static D void run(cx<S> *v) {
    const S c = S(0.70710678118654752440);
    cx<S> b0 = cadd(v[0], v[4]), b1 = cadd(v[1], v[5]), b2 = cadd(v[2], v[6]),
          b3 = cadd(v[3], v[7]);
    cx<S> d0 = csub(v[0], v[4]), d1 = csub(v[1], v[5]), d2 = csub(v[2], v[6]),
          d3 = csub(v[3], v[7]);
    dft4(b0, b1, b2, b3);
    v[0] = b0;
    v[2] = b1;
    v[4] = b2;
    v[6] = b3;
    /* e2 = -i d2; t0 = d0 + e2, t1 = d0 - e2 */
    cx<S> t0 = {d0.r + d2.i, d0.i - d2.r}, t1 = {d0.r - d2.i, d0.i + d2.r};
    /* e1 = c (p1, q1), e3 = c (p3, q3) */
    S p1 = d1.r + d1.i, q1 = d1.i - d1.r;
    S p3 = d3.i - d3.r, q3 = -(d3.r + d3.i);
    S sr = p1 + p3, si = q1 + q3, dr = p1 - p3, di = q1 - q3;
    v[1] = {fma_(c, sr, t0.r), fma_(c, si, t0.i)};
    v[5] = {fma_(-c, sr, t0.r), fma_(-c, si, t0.i)};
    v[3] = {fma_(c, di, t1.r), fma_(-c, dr, t1.i)};
    v[7] = {fma_(-c, di, t1.r), fma_(c, dr, t1.i)};
  }
};

/* DFT16 as 4 x 4: DFT4 over n2 of v[n1 + 4 n2], twiddles w16^(n1 k2),
   DFT4 over n1 into y[k2 + 4 k1]. */
template <class S> struct dft<S, 16> {
  static D cx<S> w1(cx<S> x, S C, S Sn) {
    return {fma_(x.r, C, x.i * Sn), fma_(x.i, C, -(x.r * Sn))};
  }
  static D void run(cx<S> *v) {
    const S c = S(0.70710678118654752440);
    const S C = S(0.92387953251128675613), Sn = S(0.38268343236508977173);
#pragma unroll
    for (int n1 = 0; n1 < 4; n1++)
      dft4(v[n1], v[n1 + 4], v[n1 + 8], v[n1 + 12]);
    /* u[n1][k2] is at v[n1 + 4 k2] */
    v[5] = w1(v[5], C, Sn);                                /* w^1 */
    v[9] = {c * (v[9].r + v[9].i), c * (v[9].i - v[9].r)}; /* w^2 */
    v[13] = w1(v[13], Sn, C);                              /* w^3 = (S, -C) */
    v[6] = {c * (v[6].r + v[6].i), c * (v[6].i - v[6].r)}; /* w^2 */
    v[10] = {v[10].i, -v[10].r};                           /* w^4 = -i */
    v[14] = {c * (v[14].i - v[14].r), -(c * (v[14].r + v[14].i))}; /* w^6 */
    v[7] = w1(v[7], Sn, C);                                        /* w^3 */
    v[11] = {c * (v[11].i - v[11].r), -(c * (v[11].r + v[11].i))}; /* w^6 */
    {
      cx<S> t = w1(v[15], C, Sn); /* w^9 = -w^1 */
      v[15] = {-t.r, -t.i};
    }
    cx<S> u[16];
#pragma unroll
    for (int k = 0; k < 16; k++) u[k] = v[k];
#pragma unroll
    for (int k2 = 0; k2 < 4; k2++) {
      cx<S> a0 = u[4 * k2], a1 = u[4 * k2 + 1], a2 = u[4 * k2 + 2],
            a3 = u[4 * k2 + 3];
      dft4(a0, a1, a2, a3);
      v[k2] = a0;
      v[k2 + 4] = a1;
      v[k2 + 8] = a2;
      v[k2 + 12] = a3;
    }
  }
};

/* An odd prime P's constants cos(2 pi m / P) and sin(2 pi m / P), m < P,
   as constant expressions: every index is known once the butterfly's
   loops unroll. */
template <int P> struct oddc;
template <> struct oddc<3> {
  static constexpr D double c(int m) { return m == 0 ? 1.0 : -0.5; }
  static constexpr D double s(int m) {
    return m == 0   ? 0.0
           : m == 1 ? 0.86602540378443864676
                    : -0.86602540378443864676;
  }
};
template <> struct oddc<5> {
  static constexpr D double c(int m) {
    return m == 0              ? 1.0
           : (m == 1 || m == 4) ? 0.30901699437494742410
                                : -0.80901699437494742410;
  }
  static constexpr D double s(int m) {
    return m == 0   ? 0.0
           : m == 1 ? 0.95105651629515357212
           : m == 2 ? 0.58778525229247312917
           : m == 3 ? -0.58778525229247312917
                    : -0.95105651629515357212;
  }
};
template <> struct oddc<7> {
  static constexpr D double c(int m) {
    return m == 0              ? 1.0
           : (m == 1 || m == 6) ? 0.62348980185873353053
           : (m == 2 || m == 5) ? -0.22252093395631440429
                                : -0.90096886790241912624;
  }
  static constexpr D double s(int m) {
    return m == 0   ? 0.0
           : m == 1 ? 0.78183148246802980871
           : m == 2 ? 0.97492791218182360702
           : m == 3 ? 0.43388373911755812048
           : m == 4 ? -0.43388373911755812048
           : m == 5 ? -0.97492791218182360702
                    : -0.78183148246802980871;
  }
};

/* An odd prime P: t_j = a_j + a_(P-j), d_j = a_j - a_(P-j);
   y_k = a0 + sum_j cos(2 pi jk/P) t_j - i sum_j sin(2 pi jk/P) d_j and
   y_(P-k) its conjugate pair. */
template <class S, int P> struct dft_odd {
  static D void run(cx<S> *v) {
    constexpr int H = (P - 1) / 2;
    cx<S> t[H + 1], d[H + 1];
#pragma unroll
    for (int j = 1; j <= H; j++) {
      t[j] = cadd(v[j], v[P - j]);
      d[j] = csub(v[j], v[P - j]);
    }
    cx<S> a0 = v[0], y0 = v[0];
#pragma unroll
    for (int j = 1; j <= H; j++) y0 = cadd(y0, t[j]);
    v[0] = y0;
#pragma unroll
    for (int k = 1; k <= H; k++) {
      cx<S> m = a0;
#pragma unroll
      for (int j = 1; j <= H; j++) {
        const S cj = S(oddc<P>::c((j * k) % P));
        m = {fma_(cj, t[j].r, m.r), fma_(cj, t[j].i, m.i)};
      }
      const S s1 = S(oddc<P>::s(k % P));
      cx<S> n = {s1 * d[1].r, s1 * d[1].i};
#pragma unroll
      for (int j = 2; j <= H; j++) {
        const S sj = S(oddc<P>::s((j * k) % P));
        n = {fma_(sj, d[j].r, n.r), fma_(sj, d[j].i, n.i)};
      }
      /* y_k = m - i n, y_(P-k) = m + i n */
      v[k] = {m.r + n.i, m.i - n.r};
      v[P - k] = {m.r - n.i, m.i + n.r};
    }
  }
};
template <class S> struct dft<S, 3> : dft_odd<S, 3> {};
template <class S> struct dft<S, 5> : dft_odd<S, 5> {};
template <class S> struct dft<S, 7> : dft_odd<S, 7> {};

/* Memory */

/* Points a thread holds in a pass, and shared memory's padding: one slot after
   every 2^PS. */
template <class S> struct prec;
template <> struct prec<float> {
  static constexpr int PM = 16, PS = 4;
};
template <> struct prec<double> {
  static constexpr int PM = 8, PS = 3;
};

template <int PS> D int padi(int x) { return x + (x >> PS); }

/* An operand's or a result's side. An array is promised its parts'
   alignment alone, and every point's alignment is its first byte's, the
   side's address's: a side on twice a part's alignment takes one access a
   point, any other two. The branch is uniform across a launch. */
template <class S> D bool paired(const void *p) {
  return ((uintptr_t)p & (2 * sizeof(S) - 1)) == 0;
}

/* The plan's table [off] bytes from its first. */
template <class T> D const T *table(const void *plan, int64_t off) {
  return (const T *)((const char *)plan + off);
}

/* w_L^m from the inner table: the whole table, or its first half and
   w_L^(m + L/2) = -w_L^m, exactly. */
template <class S>
D cx<S> twq(const cx<S> *t, int m, int L, int half) {
  int h2 = half ? L >> 1 : L;
  bool up = m >= h2;
  cx<S> w = ldg(t + (up ? m - h2 : m));
  if (up) w = {-w.r, -w.i};
  return w;
}

/* w_N^m = lo[m mod 2^bits] hi[m >> bits]: one product. */
template <class S>
D cx<S> tw2(const cx<S> *lo, const cx<S> *hi, int bits, int64_t m) {
  return cmul(ldg(lo + (m & ((1LL << bits) - 1))), ldg(hi + (m >> bits)));
}

/* The inner FFT */

/* One Stockham pass of radix R over a line in shared memory: butterfly
   b = j + Tl k reads points b + r Q, twiddles them by w_(Ns R)^((b mod Ns) r)
   and writes output r at (b / Ns) Ns R + b mod Ns + r Ns. */
template <class S, int R, class Pass>
D void pass_in(cx<S> *v, const cx<S> *line, int j, int Tl,
                    const Pass &p, const cx<S> *tw, int L, int half) {
  constexpr int PS = prec<S>::PS, K = prec<S>::PM / R;
  const int Q = p.q, Ns = p.ns;
#pragma unroll
  for (int k = 0; k < K; k++) {
    int b = j + Tl * k;
    if (b < Q) {
#pragma unroll
      for (int r = 0; r < R; r++) v[k * R + r] = line[padi<PS>(b + r * Q)];
      if (Ns > 1) {
        int m = (b - quot(b, p.nsm) * Ns) * p.ts;
#pragma unroll
        for (int r = 1; r < R; r++)
          v[k * R + r] = cmul(v[k * R + r], twq(tw, m * r, L, half));
      }
      dft<S, R>::run(v + k * R);
    }
  }
}

template <class S, int R, class Pass>
D void pass_out(const cx<S> *v, cx<S> *line, int j, int Tl,
                     const Pass &p) {
  constexpr int PS = prec<S>::PS, K = prec<S>::PM / R;
  const int Q = p.q, Ns = p.ns;
#pragma unroll
  for (int k = 0; k < K; k++) {
    int b = j + Tl * k;
    if (b < Q) {
      int base = quot(b, p.nsm) * Ns * (R - 1) + b;
#pragma unroll
      for (int r = 0; r < R; r++) line[padi<PS>(base + r * Ns)] = v[k * R + r];
    }
  }
}

#define NX_FFT_RADICES(X) X(2) X(3) X(4) X(5) X(7) X(8)

/* The inner FFT of [np] passes over [line], [j] the thread's place
   among its line's [tl], [pass_at(q)] pass q (its r, ns, q, ts and nsm),
   [tw] the inner table of an [l]-point line, its first half alone where
   [half]. */
template <class S, class F>
D void run_fft(cx<S> *line, int j, const cx<S> *tw, int np, int tl, int l,
                    int half, F pass_at) {
  cx<S> v[prec<S>::PM];
  for (int q = 0; q < np; q++) {
    const auto &p = pass_at(q);
    switch (p.r) {
#define NX_FFT_IN(R)                                                           \
  case R: pass_in<S, R>(v, line, j, tl, p, tw, l, half); break;
      NX_FFT_RADICES(NX_FFT_IN)
#undef NX_FFT_IN
    default:
      if constexpr (prec<S>::PM >= 16)
        pass_in<S, 16>(v, line, j, tl, p, tw, l, half);
      break;
    }
    barrier();
    switch (p.r) {
#define NX_FFT_OUT(R)                                                          \
  case R: pass_out<S, R>(v, line, j, tl, p); break;
      NX_FFT_RADICES(NX_FFT_OUT)
#undef NX_FFT_OUT
    default:
      if constexpr (prec<S>::PM >= 16) pass_out<S, 16>(v, line, j, tl, p);
      break;
    }
    barrier();
  }
}

#undef NX_FFT_RADICES

/* Real lines */

/* A real line's bins X_k, X_(h-k) from its half-length transform's
   Z_k, Z_(h-k) (Z_h = Z_0), w = w_2h^k:
   X_k = (E + U, E.i + V) / 2, X_(h-k) = (E.r - U, V - E.i) / 2, where
   E = Z_k + conj Z_(h-k), G = Z_k - conj Z_(h-k), U = c G.i + s G.r,
   V = s G.i - c G.r. */
template <class S>
D void split_pair(cx<S> a, cx<S> b, cx<S> w, cx<S> &xk, cx<S> &xh) {
  cx<S> bc = cconj(b);
  cx<S> E = cadd(a, bc), G = csub(a, bc);
  S U = fma_(w.r, G.i, w.i * G.r), V = fma_(-w.r, G.r, w.i * G.i);
  const S half = S(0.5);
  xk = {half * (E.r + U), half * (E.i + V)};
  xh = {half * (E.r - U), half * (V - E.i)};
}

/* The half-length points of a real line from its bins X_k, X_(h-k), the
   imaginary parts of X_0 and X_h dropped by the caller, w = w_2h^k:
   Z_k = (E.r - U, E.i + V), Z_(h-k) = (E.r + U, V - E.i), where
   E = X_k + conj X_(h-k), G = X_k - conj X_(h-k), with w' = conj w,
   U = c G.i + s' G.r, V = c G.r - s' G.i. Returns them conjugated. */
template <class S>
D void hpre_pair(cx<S> a, cx<S> b, cx<S> w, cx<S> &zk, cx<S> &zh) {
  cx<S> bc = cconj(b);
  cx<S> E = cadd(a, bc), G = csub(a, bc);
  S sp = -w.i;
  S U = fma_(w.r, G.i, sp * G.r), V = fma_(w.r, G.r, -(sp * G.i));
  zk = {E.r - U, -(E.i + V)};
  zh = {E.r + U, -(V - E.i)};
}

/* A step

   One launch of fft over its blocks of lines, from the library's view [w]
   of the launch: each of the step's words a member function of its name,
   read where used, the sides' addresses (src, dst), the plan's tables
   (tw, chirp, bspec, glo, ghi, rlo, rhi, rlog), pass q (pass) and a
   virtual line's place (place). pld is a point's load through the
   coherent path, for a launch that reads points it then writes. */

/* A block's lines in shared memory: each one's first element on each
   side and its butterfly b, b mod Ns and b / Ns. */
struct fft_lines {
  int64_t *ain, *aout, *b, *bm, *bd;
};

/* Point r of line i of the block: the operand's point j = b + r M. */
template <class S, class W>
D cx<S> fetch(const W &w, const fft_lines &ln, bool pin, int i, int r) {
  const int64_t b = ln.b[i], j = b + (int64_t)r * w.m(), a = ln.ain[i];
  const int ld = w.ld();
  const int64_t ps = w.ps_in();
  cx<S> x = {S(0), S(0)};
  if (b < 0 || j >= w.nsrc()) return x;
  if (ld == NX_FFT_LD_C || ld == NX_FFT_LD_HC) {
    /* LD_HC completes the bins: X_j = conj X_(n-j) above n / 2. */
    const int64_t nh = w.nh();
    const bool up = ld == NX_FFT_LD_HC && j > nh / 2;
    x = gld((const cx<S> *)w.src() + a + (up ? nh - j : j) * ps, pin);
    if (up) x.i = -x.i;
    if (ld == NX_FFT_LD_HC && j == 0) x.i = S(0);
  } else {
    const S *xr = (const S *)w.src() + a;
    const int64_t m = ld == NX_FFT_LD_RP ? 2 * j : j;
    x.r = ldgr(xr + m * ps);
    if (ld == NX_FFT_LD_RP) x.i = ldgr(xr + (m + 1) * ps);
  }
  if (w.conj_in()) x.i = -x.i;
  if (w.chirp_in()) x = cmul(x, ldg(w.chirp() + j));
  const int64_t gts = w.gts();
  if (gts) x = cmul(x, tw2<S>(w.glo(), w.ghi(), w.g_bits(), ln.bm[i] * r * gts));
  return x;
}

/* Output k of line i of the block, stored at the result's point
   (b / Ns) Ns L + b mod Ns + k Ns. */
template <class S, class W>
D void put(const W &w, const fft_lines &ln, const cx<S> *sh, bool pout, int i, int k) {
  constexpr int PS = prec<S>::PS;
  const int64_t b = ln.b[i];
  if (b < 0) return;
  const int64_t ns = w.ns();
  const int l = w.l();
  const int64_t ko = ln.bd[i] * ns * l + ln.bm[i] + (int64_t)k * ns, a = ln.aout[i];
  if (ko >= w.limit()) return;
  const cx<S> *line = sh + i * w.lp();
  cx<S> x;
  if (!w.rader())
    x = line[padi<PS>(k)];
  else {
    /* y_k = x_0 + c_q, k = g^(-q); y_0 from slot L + 1. */
    const int q = k ? l - ldg(w.rlog() + k) : 0;
    x = k ? cadd(cconj(line[padi<PS>(q == l ? 0 : q)]), line[padi<PS>(l)]) : line[padi<PS>(l + 1)];
  }
  const int post = w.post();
  if (post == NX_FFT_POST_BMUL)
    x = cconj(cmul(x, ldg(w.bspec() + ko)));
  else if (post == NX_FFT_POST_BFIN)
    x = cmul(cconj(x), ldg(w.chirp() + ko));
  if (w.conj_out()) x.i = -x.i;
  const int st = w.st();
  const int64_t ps = w.ps_out();
  if (st == NX_FFT_ST_C) {
    gst((cx<S> *)w.dst() + a + ko * ps, x, pout);
  } else {
    S *yr = (S *)w.dst() + a;
    const int64_t m = st == NX_FFT_ST_RP ? 2 * ko : ko;
    gstr(yr + m * ps, x.r);
    if (st == NX_FFT_ST_RP) gstr(yr + (m + 1) * ps, x.i);
  }
}

/* The step's ops on [line], [jt] the thread's place among its line's. */
template <class S, class W> D void ops(const W &w, cx<S> *line, int jt) {
  constexpr int PS = prec<S>::PS;
  const int nops = w.nops(), tl = w.tl(), l = w.l(), nh = (int)w.nh();
  for (int o = 0; o < nops; o++) {
    switch (w.op(o)) {
    case NX_FFT_OP_FFT:
      run_fft<S>(line, jt, w.tw(), w.np(), tl, l, w.half(),
                 [&](int q) -> decltype(auto) { return w.pass(q); });
      break;
    case NX_FFT_OP_CHIRP:
      for (int k = jt; k < l; k += tl) {
        cx<S> x = {S(0), S(0)};
        if (k < nh) x = cmul(line[padi<PS>(k)], ldg(w.chirp() + k));
        line[padi<PS>(k)] = x;
      }
      barrier();
      break;
    case NX_FFT_OP_BMUL:
      for (int k = jt; k < l; k += tl) line[padi<PS>(k)] = cconj(cmul(line[padi<PS>(k)], ldg(w.bspec() + k)));
      barrier();
      break;
    case NX_FFT_OP_BFIN:
      for (int k = jt; k < nh; k += tl) line[padi<PS>(k)] = cmul(cconj(line[padi<PS>(k)]), ldg(w.chirp() + k));
      barrier();
      break;
    case NX_FFT_OP_RMUL:
      /* Rader: y_0 = A_0 + x_0 into slot L + 1, then conj(A B'). */
      for (int k = jt; k < l; k += tl) {
        cx<S> a = line[padi<PS>(k)];
        if (k == 0) line[padi<PS>(l + 1)] = cadd(a, line[padi<PS>(l)]);
        line[padi<PS>(k)] = cconj(cmul(a, ldg(w.bspec() + k)));
      }
      barrier();
      break;
    case NX_FFT_OP_SPLIT:
      for (int k = jt; k <= nh / 2; k += tl) {
        const int k2 = k ? nh - k : 0;
        cx<S> xk, xh;
        split_pair(line[padi<PS>(k)], line[padi<PS>(k2)], tw2<S>(w.rlo(), w.rhi(), w.r_bits(), k), xk, xh);
        line[padi<PS>(k)] = xk;
        line[padi<PS>(nh - k)] = xh;
      }
      barrier();
      break;
    case NX_FFT_OP_HPRE:
      for (int k = jt; k <= nh / 2; k += tl) {
        cx<S> a = line[padi<PS>(k)], b = line[padi<PS>(nh - k)], zk, zh;
        if (k == 0) a.i = b.i = S(0);
        hpre_pair(a, b, tw2<S>(w.rlo(), w.rhi(), w.r_bits(), k), zk, zh);
        line[padi<PS>(k)] = zk;
        if (k && 2 * k != nh) line[padi<PS>(nh - k)] = zh;
      }
      barrier();
      break;
    }
  }
}

/* The step over blocks [blk0], [blk0 + blks], ... of the lines, [t] the
   thread's place in its group, with [smem] the group's shared memory:
   the lines' places, then their points. Lines are loaded side by side
   (lf) or each line's points in turn, and stored so. */
template <class S, class W> D void fft_step(const W &w, unsigned char *smem, int t, int64_t blk0, int64_t blks) {
  constexpr int PS = prec<S>::PS;
  const int G = w.g(), Tl = w.tl(), T = G * Tl, lp = w.lp(), gshift = w.gshift();
  const int it = t / Tl, jt = t - it * Tl;
  int64_t *s = (int64_t *)smem;
  const fft_lines ln = {s, s + G, s + 2 * G, s + 3 * G, s + 4 * G};
  cx<S> *sh = (cx<S> *)(smem + ((5 * G * 8 + 15) & ~15));
  const int64_t nv = w.nv(), nblk = (nv + G - 1) >> gshift;
  const bool pin = paired<S>(w.src()), pout = paired<S>(w.dst());

  for (int64_t blk = blk0; blk < nblk; blk += blks) {
    if (t < G) {
      const int64_t v = blk * G + t;
      if (v < nv)
        w.place(v, ln.ain[t], ln.aout[t], ln.b[t], ln.bd[t], ln.bm[t]);
      else
        ln.b[t] = -1;
    }
    barrier();

    {
      const bool lf = w.lf_ld();
      const int ne = lf ? G * w.lld() : w.lld(), step = lf ? T : Tl;
      UNROLL(8)
      for (int e = lf ? t : jt; e < ne; e += step) {
        const int i = lf ? e & (G - 1) : it, r = lf ? e >> gshift : e;
        /* Rader: point j of a prime line goes to slot log_g j, point 0 to L. */
        const int at = w.rader() ? (r ? ldg(w.rlog() + r) : w.l()) : r;
        sh[i * lp + padi<PS>(at)] = fetch<S>(w, ln, pin, i, r);
      }
    }
    barrier();

    ops<S>(w, sh + it * lp, jt);

    {
      const bool lf = w.lf_st();
      const int ne = lf ? G * w.lst() : w.lst(), step = lf ? T : Tl;
      UNROLL(4)
      for (int e = lf ? t : jt; e < ne; e += step) put<S>(w, ln, sh, pout, lf ? e & (G - 1) : it, lf ? e >> gshift : e);
    }
    barrier();
  }
}

/* Pair k < h/2 + 1 of long real line l: the split (r2c, in place on dst)
   or the pre-pass (c2r, from src into dst, h points a line, conjugated),
   from the library's view [w] of the launch, as fft_step's. */
template <class S, class W> D void real_pair(const W &w, int64_t l, int64_t k, bool pin, bool pout) {
  const int64_t h = w.h(), o = w.out_at(l), pso = w.ps_out();
  const cx<S> wk = tw2<S>(w.rlo(), w.rhi(), w.r_bits(), k);
  cx<S> *y = (cx<S> *)w.dst();
  if (w.split()) {
    cx<S> xk, xh;
    split_pair(pld(y + o + k * pso, pout), pld(y + o + (k ? h - k : 0) * pso, pout), wk, xk, xh);
    gst(y + o + k * pso, xk, pout);
    gst(y + o + (h - k) * pso, xh, pout);
    return;
  }
  const cx<S> *x = (const cx<S> *)w.src();
  const int64_t a = w.in_at(l), psi = w.ps_in();
  cx<S> xa = gld(x + a + k * psi, pin), xb = gld(x + a + (h - k) * psi, pin), zk, zh;
  if (k == 0) xa.i = xb.i = S(0);
  hpre_pair(xa, xb, wk, zk, zh);
  gst(y + o + k * pso, zk, pout);
  if (k && 2 * k != h) gst(y + o + (h - k) * pso, zh, pout);
}

#endif
