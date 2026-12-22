/*---------------------------------------------------------------------------
   Copyright (c) 2026 The Raven authors. All rights reserved.
   SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*/

/* The factorisations' steps: cholesky, lu, qr and solve_triangular,
   batched, at float32, float64, complex64 and complex128 (kernels.h,
   Factorisations). factor.ml plans them.

   The steps are nx.amd's and nx.cuda's alike, in lib/gpu/la.h, which
   states their arithmetic. Here each stages its words, reads them into a
   struct whose fields bear la.h's names, and takes its place: a group
   strides over its launch's units, a unit being a group's matrices or,
   with P > 1, one group's rows of a matrix, at the LDS offsets the words
   give. The row interchanges and the elementwise steps are nx.amd's own.
   A matrix's G work-items are 16 or 32 lanes of one wave, several
   matrices a group, or the whole group. */

#include <stdint.h>

/* nx_kinds.h's complex division, whose functions are inlined as every
   other device function is. */
#pragma clang attribute push(__attribute__((always_inline)), apply_to = function)
#include <math.h>
#include "nx_kinds.h"
#pragma clang attribute pop

/* math.h's names for the builtins are macros; names.h gives them as
   overloads of float and double. */
#undef fabs
#undef fma
#undef sqrt

#include "names.h"
#include "cx.h"

namespace la {

#include "la.h"

/* The group's LDS beyond its static variables, as the launch sizes it. */
extern "C" __attribute__((shared, aligned(16))) uint8_t nx_la_lds[];

/* Words

   A group stages its kernel's words into LDS once ({!stage}), before any
   other work, and reads them there, so a loop that reads a word reads
   LDS. */

constexpr int cmax(int a, int b) { return a < b ? b : a; }

constexpr int staged_most = cmax(
    cmax(cmax(NX_LA_TRSM_WORDS, NX_LA_PANEL_WORDS),
         cmax(NX_LA_CHOL_WORDS, NX_LA_QR_WORDS)),
    cmax(cmax(NX_LA_GATHER_WORDS, NX_LA_FINISH_WORDS),
         cmax(cmax(NX_LA_DIAG_WORDS, NX_LA_QR_OUT_WORDS),
              cmax(NX_LA_DENSE_WORDS, NX_LA_IOTA_WORDS))));

static SHARED int64_t la_staged[staged_most];

/* The kernel's first [n] words, staged by NX_LA_TRSM_THREADS work-items,
   the fewest a factor kernel's group has. */
DEVICE const int64_t *staged(int n) {
  stage(la_staged, n, NX_LA_TRSM_THREADS);
  return la_staged;
}

/* Triangular solve leaf */

/* The words of a triangular solve. */
struct TrsmWords {
  const uint8_t *l, *src;
  uint8_t *x;
  int64_t sl, lrs, lcs, sx, xrs, xcs;
  int n;
  int64_t r;
  bool conj, unit, whole;
};

/* Column g of the launch is column g mod r of matrix g / r. */
template <typename T> DEVICE void trsm(void) {
  const int64_t *w = staged(NX_LA_TRSM_WORDS);
  TrsmWords p;
  p.l = address<const uint8_t>(w, NX_LA_TRSM_L);
  p.x = address<uint8_t>(w, NX_LA_TRSM_X);
  p.src = address<const uint8_t>(w, NX_LA_TRSM_SRC);
  p.sl = uniform(w[NX_LA_TRSM_SL]);
  p.lrs = uniform(w[NX_LA_TRSM_LRS]);
  p.lcs = uniform(w[NX_LA_TRSM_LCS]);
  p.sx = uniform(w[NX_LA_TRSM_SX]);
  p.xrs = uniform(w[NX_LA_TRSM_XRS]);
  p.xcs = uniform(w[NX_LA_TRSM_XCS]);
  p.n = (int)uniform(w[NX_LA_TRSM_N]);
  p.r = uniform(w[NX_LA_TRSM_R]);
  const int64_t total = uniform(w[NX_LA_TRSM_MATRICES]) * p.r;
  p.conj = uniform(w[NX_LA_TRSM_CONJ]) != 0;
  p.unit = uniform(w[NX_LA_TRSM_UNIT]) != 0;
  p.whole = uniform(w[NX_LA_TRSM_WHOLE]) != 0;
  const int64_t stride = uniform(w[NX_LA_TRSM_GROUPS]) * NX_LA_TRSM_THREADS;
  const int tid = (int)item();
  const bool small = is_small(total);
  for (int64_t g = (int64_t)group_x() * NX_LA_TRSM_THREADS + tid; g < total;
       g += stride) {
    int64_t z = g;
    const int64_t col = split(z, p.r, small);
    trsm_col<T>(p, z, col, (T *)nx_la_lds, tid);
  }
}

/* LU panel */

/* The words of a panel launch. */
struct PanelWords {
  uint8_t *a, *spill, *slots;
  int64_t *piv, *src_of, *perm;
  const uint8_t *src;
  int64_t sbat, lda, spiv, sperm, m, c0, w, matrices, per, P, ld,
      spill_bytes, slot_bytes, cands_parity, row, head, pos, k;
  int G, mats;
  bool in_lds;
};

DEVICE PanelWords panel_words(void) {
  const int64_t *w = staged(NX_LA_PANEL_WORDS);
  PanelWords p;
  p.a = address<uint8_t>(w, NX_LA_PANEL_A);
  p.piv = address<int64_t>(w, NX_LA_PANEL_PIV);
  p.src_of = address<int64_t>(w, NX_LA_PANEL_SRC_OF);
  p.src = address<const uint8_t>(w, NX_LA_PANEL_SRC);
  p.perm = address<int64_t>(w, NX_LA_PANEL_PERM);
  p.spill = address<uint8_t>(w, NX_LA_PANEL_SPILL);
  p.slots = address<uint8_t>(w, NX_LA_PANEL_SLOTS);
  p.sbat = uniform(w[NX_LA_PANEL_SBAT]);
  p.lda = uniform(w[NX_LA_PANEL_LDA]);
  p.spiv = uniform(w[NX_LA_PANEL_SPIV]);
  p.sperm = uniform(w[NX_LA_PANEL_SPERM]);
  p.m = uniform(w[NX_LA_PANEL_M]);
  p.c0 = uniform(w[NX_LA_PANEL_C0]);
  p.w = uniform(w[NX_LA_PANEL_W]);
  p.matrices = uniform(w[NX_LA_PANEL_MATRICES]);
  p.per = uniform(w[NX_LA_PANEL_PER]);
  p.P = uniform(w[NX_LA_PANEL_P]);
  p.G = (int)uniform(w[NX_LA_PANEL_G]);
  p.mats = (int)uniform(w[NX_LA_PANEL_MATS]);
  p.ld = uniform(w[NX_LA_PANEL_LD]);
  p.in_lds = uniform(w[NX_LA_PANEL_IN_LDS]) != 0;
  p.spill_bytes = uniform(w[NX_LA_PANEL_SPILL_BYTES]);
  p.slot_bytes = uniform(w[NX_LA_PANEL_SLOT_BYTES]);
  p.cands_parity = uniform(w[NX_LA_PANEL_CANDS_PARITY]);
  p.row = uniform(w[NX_LA_PANEL_ROW]);
  p.head = uniform(w[NX_LA_PANEL_HEAD]);
  p.pos = uniform(w[NX_LA_PANEL_POS]);
  p.k = uniform(w[NX_LA_PANEL_K]);
  return p;
}

/* One unit of a panel launch: a group's matrices, or one group's rows of
   a matrix with P > 1. LDS holds the candidates of each step parity,
   with P > 1 the pivot row, then each matrix's tile and positions. */
template <typename T> DEVICE void lu_unit(const PanelWords &p, int64_t unit) {
  uint8_t *lds = nx_la_lds;
  const bool many = p.P > 1;
  Lu<T, PanelWords> s{p};
  s.G = many ? NX_LA_THREADS : p.G;
  const int g = (int)item() / s.G;
  s.lane = (int)item() % s.G;
  s.z = many ? unit / p.P : unit * p.mats + g;
  s.q = many ? unit % p.P : 0;
  /* A matrix's whole lanes: G <= 32 lanes end together. */
  if (g >= p.mats || s.z >= p.matrices) return;
  s.init();
  T *us = (T *)(lds + p.row);
  uint8_t *base = p.in_lds ? lds + p.head + g * p.spill_bytes
                           : p.spill + (many ? unit : s.z) * p.spill_bytes;
  lu_run(s, many, 0, NX_LA_THREADS, lds, p.cands_parity, us, (T *)base, (int64_t *)(base + p.pos));
}

template <typename T> DEVICE void lu_panel(void) {
  const PanelWords p = panel_words();
  const int64_t units = p.P > 1 ? p.matrices * p.P : ceil_div(p.matrices, p.mats);
  const int64_t groups = uniform(la_staged[NX_LA_PANEL_GROUPS]);
  for (int64_t u = group_x(); u < units; u += groups) {
    lu_unit<T>(p, u);
    /* The next unit reuses the LDS. */
    barrier();
  }
}

/* Row interchanges */

/* A panel's interchanges on each matrix's columns outside the panel and
   on perm: rows c0 + t and pivots[c0 + t], t < steps, the only rows that
   moved, take the rows src_of names, all read before any is written. A
   group takes a matrix's 64 words of 4 bytes of each of those rows, from
   the columns left of the panel then right of it, staged in LDS; the
   matrix's first group takes perm too. */
#define GATHER_WORDS 64

/* Row t of the moved ones: the row it is, the row it takes, the words it
   takes and its perm. An LU panel takes at most 64 steps. */
static SHARED int64_t gather_rows[2 * NX_LA_LEAF], gather_from[2 * NX_LA_LEAF];
static SHARED uint32_t gather_vals[2 * NX_LA_LEAF][GATHER_WORDS];
static SHARED int64_t gather_perm[2 * NX_LA_LEAF];

template <int W> DEVICE void gather_words(const int64_t *w) {
  int64_t *rows = gather_rows, *from = gather_from, *pvals = gather_perm;
  uint32_t(*vals)[GATHER_WORDS] = gather_vals;
  uint32_t *a0 = address<uint32_t>(w, NX_LA_GATHER_A);
  const int64_t *piv0 = address<const int64_t>(w, NX_LA_GATHER_PIV);
  const int64_t *src0 = address<const int64_t>(w, NX_LA_GATHER_SRC_OF);
  int64_t *perm0 = address<int64_t>(w, NX_LA_GATHER_PERM);
  const int64_t sbat = uniform(w[NX_LA_GATHER_SBAT]), lda = uniform(w[NX_LA_GATHER_LDA]),
                n = uniform(w[NX_LA_GATHER_N]), spiv = uniform(w[NX_LA_GATHER_SPIV]),
                sperm = uniform(w[NX_LA_GATHER_SPERM]), m = uniform(w[NX_LA_GATHER_M]),
                c0 = uniform(w[NX_LA_GATHER_C0]), pw = uniform(w[NX_LA_GATHER_W]),
                steps = uniform(w[NX_LA_GATHER_STEPS]),
                matrices = uniform(w[NX_LA_GATHER_MATRICES]),
                groups = uniform(w[NX_LA_GATHER_GROUPS]);
  const int64_t mp = m - c0, t2 = 2 * steps;
  const int64_t outside = (n - pw) * W, blocks = ceil_div(outside, GATHER_WORDS);
  const int64_t per = blocks > 0 ? blocks : 1, units = matrices * per;
  const bool small = is_small(units);

  for (int64_t u = group_x(); u < units; u += groups) {
    int64_t z = u;
    const int64_t blk = split(z, per, small);
    const int64_t *piv = piv0 + z * spiv + c0;
    const int64_t *src_of = src0 + z * mp;
    barrier();
    for (int64_t t = item(); t < t2; t += NX_LA_THREADS) {
      const int64_t r = t < steps ? t : piv[t - steps] - c0;
      rows[t] = r;
      from[t] = src_of[r];
    }
    barrier();
    /* Word e of a row: column e / W outside the panel. */
    uint32_t *a = a0 + (z * sbat + c0 * lda) * W;
    const int64_t e0 = blk * GATHER_WORDS;
    for (int64_t x = item(); x < t2 * GATHER_WORDS; x += NX_LA_THREADS) {
      const int64_t t = x / GATHER_WORDS, e = e0 + x % GATHER_WORDS;
      if (e >= outside) continue;
      const int64_t col = e / W < c0 ? e / W : e / W + pw;
      vals[t][x % GATHER_WORDS] = a[from[t] * lda * W + col * W + e % W];
    }
    int64_t *perm = perm0 + z * sperm + c0;
    if (blk == 0)
      for (int64_t t = item(); t < t2; t += NX_LA_THREADS) pvals[t] = perm[from[t]];
    barrier();
    for (int64_t x = item(); x < t2 * GATHER_WORDS; x += NX_LA_THREADS) {
      const int64_t t = x / GATHER_WORDS, e = e0 + x % GATHER_WORDS;
      if (e >= outside) continue;
      const int64_t col = e / W < c0 ? e / W : e / W + pw;
      a[rows[t] * lda * W + col * W + e % W] = vals[t][x % GATHER_WORDS];
    }
    if (blk == 0)
      for (int64_t t = item(); t < t2; t += NX_LA_THREADS) perm[rows[t]] = pvals[t];
  }
}

DEVICE void gather(void) {
  const int64_t *w = staged(NX_LA_GATHER_WORDS);
  switch (uniform(w[NX_LA_GATHER_FMT])) {
  case NX_LA_F32: gather_words<1>(w); break;
  case NX_LA_C128: gather_words<4>(w); break;
  default: gather_words<2>(w);
  }
}

/* The identity's rows: perm[g] = g mod m. */
DEVICE void iota(void) {
  const int64_t *w = staged(NX_LA_IOTA_WORDS);
  int64_t *perm = address<int64_t>(w, NX_LA_IOTA_PERM);
  const int64_t m = uniform(w[NX_LA_IOTA_M]), total = uniform(w[NX_LA_IOTA_TOTAL]);
  const int64_t stride = uniform(w[NX_LA_IOTA_GROUPS]) * NX_LA_THREADS;
  for (int64_t g = (int64_t)group_x() * NX_LA_THREADS + item(); g < total; g += stride)
    perm[g] = g % m;
}

/* Cholesky */

/* The words of a Cholesky block. */
struct CholWords {
  uint8_t *a;
  int32_t *fail;
  const uint8_t *src;
  int64_t sbat, lda, cs, k;
  int nb, ld;
  bool upper;
};

/* G work-items a matrix, [mats] a group, rows ld apart in LDS and
   matrices stride bytes apart. */
template <typename T> DEVICE void chol(void) {
  const int64_t *w = staged(NX_LA_CHOL_WORDS);
  CholWords p;
  p.a = address<uint8_t>(w, NX_LA_CHOL_A);
  p.fail = address<int32_t>(w, NX_LA_CHOL_FAIL);
  p.src = address<const uint8_t>(w, NX_LA_CHOL_SRC);
  p.sbat = uniform(w[NX_LA_CHOL_SBAT]);
  p.lda = uniform(w[NX_LA_CHOL_LDA]);
  p.cs = uniform(w[NX_LA_CHOL_CS]);
  p.k = uniform(w[NX_LA_CHOL_K]);
  const int64_t matrices = uniform(w[NX_LA_CHOL_MATRICES]), groups = uniform(w[NX_LA_CHOL_GROUPS]);
  p.nb = (int)uniform(w[NX_LA_CHOL_NB]);
  p.ld = (int)uniform(w[NX_LA_CHOL_LD]);
  const int G = (int)uniform(w[NX_LA_CHOL_G]), mats = (int)uniform(w[NX_LA_CHOL_MATS]);
  const int64_t stride = uniform(w[NX_LA_CHOL_STRIDE]);
  p.upper = uniform(w[NX_LA_CHOL_UPPER]) != 0;
  const int g = (int)item() / G, lane = (int)item() % G;
  T *tile = (T *)(nx_la_lds + g * stride);
  const int64_t units = ceil_div(matrices, mats);

  for (int64_t u = group_x(); u < units; u += groups) {
    barrier();
    const int64_t z = u * mats + g;
    if (g >= mats || z >= matrices) continue;
    chol_matrix<T>(p, z, tile, G, lane, 0);
  }
}

template <typename T> DEVICE void chol_finish_t(const int64_t *w) {
  T *a0 = address<T>(w, NX_LA_FINISH_A);
  const int32_t *fail = address<const int32_t>(w, NX_LA_FINISH_FAIL);
  const int64_t n = uniform(w[NX_LA_FINISH_N]), nn = n * n,
                total = nn * uniform(w[NX_LA_FINISH_MATRICES]);
  const bool upper = uniform(w[NX_LA_FINISH_UPPER]) != 0,
             tr = uniform(w[NX_LA_FINISH_TR]) != 0;
  const int64_t stride = uniform(w[NX_LA_FINISH_GROUPS]) * NX_LA_THREADS;
  const bool small = is_small(total);
  for (int64_t g = (int64_t)group_x() * NX_LA_THREADS + item(); g < total; g += stride) {
    int64_t z = g;
    const int64_t e = split(z, nn, small);
    int64_t i = e;
    const int64_t j = split(i, n, small);
    chol_finish_at<T>(a0 + z * nn, fail[z] != 0, e, i, j, n, upper, tr);
  }
}

DEVICE void chol_finish(void) {
  const int64_t *w = staged(NX_LA_FINISH_WORDS);
  switch (uniform(w[NX_LA_FINISH_FMT])) {
  case NX_LA_F32: chol_finish_t<float>(w); break;
  case NX_LA_F64: chol_finish_t<double>(w); break;
  case NX_LA_C64: chol_finish_t<cf>(w); break;
  default: chol_finish_t<cd>(w);
  }
}

/* Triangular solves' diagonal, then x NaN for a flagged matrix. */
template <typename R> DEVICE void diag_zero_parts(const int64_t *w, int P) {
  const R *a0 = address<const R>(w, NX_LA_DIAG_A);
  int32_t *flag = address<int32_t>(w, NX_LA_DIAG_FLAG);
  const int64_t sa = uniform(w[NX_LA_DIAG_SA]), sd = uniform(w[NX_LA_DIAG_SD]), n = uniform(w[NX_LA_DIAG_N]);
  const int64_t total = n * uniform(w[NX_LA_DIAG_MATRICES]);
  const int64_t stride = uniform(w[NX_LA_DIAG_GROUPS]) * NX_LA_THREADS;
  const bool small = is_small(total);
  for (int64_t g = (int64_t)group_x() * NX_LA_THREADS + item(); g < total; g += stride) {
    int64_t z = g;
    const int64_t i = split(z, n, small);
    diag_zero_at<R>(a0, flag, z, i, sa, sd, P);
  }
}

DEVICE void diag_zero(void) {
  const int64_t *w = staged(NX_LA_DIAG_WORDS);
  switch (uniform(w[NX_LA_DIAG_FMT])) {
  case NX_LA_F32: diag_zero_parts<float>(w, 1); break;
  case NX_LA_F64: diag_zero_parts<double>(w, 1); break;
  case NX_LA_C64: diag_zero_parts<float>(w, 2); break;
  default: diag_zero_parts<double>(w, 2);
  }
}

template <typename R> DEVICE void nan_where_parts(const int64_t *w, int P) {
  R *x0 = address<R>(w, NX_LA_DIAG_X);
  const int32_t *flag = address<const int32_t>(w, NX_LA_DIAG_FLAG);
  const int64_t sx = uniform(w[NX_LA_DIAG_SX]), xn = uniform(w[NX_LA_DIAG_XN]);
  const int64_t total = xn * uniform(w[NX_LA_DIAG_MATRICES]);
  const int64_t stride = uniform(w[NX_LA_DIAG_GROUPS]) * NX_LA_THREADS;
  const bool small = is_small(total);
  for (int64_t g = (int64_t)group_x() * NX_LA_THREADS + item(); g < total; g += stride) {
    int64_t z = g;
    const int64_t i = split(z, xn, small);
    nan_at<R>(x0, flag, z, i, sx, P);
  }
}

DEVICE void nan_where(void) {
  const int64_t *w = staged(NX_LA_DIAG_WORDS);
  switch (uniform(w[NX_LA_DIAG_FMT])) {
  case NX_LA_F32: nan_where_parts<float>(w, 1); break;
  case NX_LA_F64: nan_where_parts<double>(w, 1); break;
  case NX_LA_C64: nan_where_parts<float>(w, 2); break;
  default: nan_where_parts<double>(w, 2);
  }
}

/* QR */

/* The words of a QR panel launch. */
struct QrWords {
  uint8_t *a, *tau, *v, *t, *q, *r, *spill, *parts;
  int64_t sbat, lda, stau, sv, st, ldto, qc, n, m, c0, w, matrices, per, P,
      ld, most, spill_bytes, parts_stride, stride, tc, ts, gram, mx, parts_at,
      tile_at, store, drow, gstore, stage, k;
  int G, mats;
  bool in_lds, parts_in_lds;
};

DEVICE QrWords qr_words(void) {
  const int64_t *w = staged(NX_LA_QR_WORDS);
  QrWords p;
  p.a = address<uint8_t>(w, NX_LA_QR_A);
  p.tau = address<uint8_t>(w, NX_LA_QR_TAU);
  p.v = address<uint8_t>(w, NX_LA_QR_V);
  p.t = address<uint8_t>(w, NX_LA_QR_T);
  p.q = address<uint8_t>(w, NX_LA_QR_Q);
  p.r = address<uint8_t>(w, NX_LA_QR_R);
  p.spill = address<uint8_t>(w, NX_LA_QR_SPILL);
  p.parts = address<uint8_t>(w, NX_LA_QR_PARTS);
  p.sbat = uniform(w[NX_LA_QR_SBAT]);
  p.lda = uniform(w[NX_LA_QR_LDA]);
  p.stau = uniform(w[NX_LA_QR_STAU]);
  p.sv = uniform(w[NX_LA_QR_SV]);
  p.st = uniform(w[NX_LA_QR_ST]);
  p.ldto = uniform(w[NX_LA_QR_LDTO]);
  p.qc = uniform(w[NX_LA_QR_QC]);
  p.n = uniform(w[NX_LA_QR_N]);
  p.m = uniform(w[NX_LA_QR_M]);
  p.c0 = uniform(w[NX_LA_QR_C0]);
  p.w = uniform(w[NX_LA_QR_W]);
  p.matrices = uniform(w[NX_LA_QR_MATRICES]);
  p.per = uniform(w[NX_LA_QR_PER]);
  p.P = uniform(w[NX_LA_QR_P]);
  p.G = (int)uniform(w[NX_LA_QR_G]);
  p.mats = (int)uniform(w[NX_LA_QR_MATS]);
  p.ld = uniform(w[NX_LA_QR_LD]);
  p.in_lds = uniform(w[NX_LA_QR_IN_LDS]) != 0;
  p.parts_in_lds = uniform(w[NX_LA_QR_PARTS_IN_LDS]) != 0;
  p.most = uniform(w[NX_LA_QR_MOST]);
  p.spill_bytes = uniform(w[NX_LA_QR_SPILL_BYTES]);
  p.parts_stride = uniform(w[NX_LA_QR_PARTS_STRIDE]);
  p.stride = uniform(w[NX_LA_QR_STRIDE]);
  p.tc = uniform(w[NX_LA_QR_TC]);
  p.ts = uniform(w[NX_LA_QR_TS]);
  p.gram = uniform(w[NX_LA_QR_GRAM]);
  p.mx = uniform(w[NX_LA_QR_MX]);
  p.parts_at = uniform(w[NX_LA_QR_PARTS_AT]);
  p.tile_at = uniform(w[NX_LA_QR_TILE_AT]);
  p.store = uniform(w[NX_LA_QR_STORE]);
  p.drow = uniform(w[NX_LA_QR_DROW]);
  p.gstore = uniform(w[NX_LA_QR_GSTORE]);
  p.stage = uniform(w[NX_LA_QR_STAGE]);
  p.k = uniform(w[NX_LA_QR_K]);
  return p;
}

/* One unit of a QR panel launch: a group's matrices, or one group's rows
   of a matrix with P > 1. A matrix's LDS, at the offsets the words give:
   vals [most], tc [w], T [w²], the pairs [w (w − 1) / 2], M [w qc] where
   Q is stored; then, where they fit, the reductions' store and the
   tile. */
template <typename T> DEVICE void qr_unit(const QrWords &p, int64_t unit) {
  uint8_t *lds = nx_la_lds;
  const bool many = p.P > 1;
  const int G = many ? NX_LA_THREADS : p.G;
  const int g = (int)item() / G;
  Qr<T, QrWords> s{p};
  s.z = many ? unit / p.P : unit * p.mats + g;
  s.q = many ? unit % p.P : 0;
  if (g >= p.mats || s.z >= p.matrices) return;
  s.G = G;
  s.lane = (int)item() % G;
  s.hmask = 0;
  s.init();
  s.store = p.store;
  uint8_t *mine = lds + g * p.stride;
  s.vals = (T *)mine;
  s.tc = (T *)(mine + p.tc);
  s.ts = (T *)(mine + p.ts);
  s.parts = p.parts_in_lds ? (T *)(mine + p.parts_at) : (T *)p.parts + s.z * p.parts_stride;
  s.tile = p.in_lds ? (T *)(mine + p.tile_at) : (T *)(p.spill + (many ? unit : s.z) * p.spill_bytes);
  s.drow = s.parts + p.drow;
  qr_run(s, many, (T *)(mine + p.gram), (T *)(mine + p.mx), s.parts + p.gstore);
}

template <typename T> DEVICE void qr_panel(void) {
  const QrWords p = qr_words();
  const int64_t units = p.P > 1 ? p.matrices * p.P : ceil_div(p.matrices, p.mats);
  const int64_t groups = uniform(la_staged[NX_LA_QR_GROUPS]);
  for (int64_t u = group_x(); u < units; u += groups) {
    qr_unit<T>(p, u);
    /* The next unit reuses the LDS. */
    barrier();
  }
}

/* QR's other steps */

/* QR's q and r, each element in turn. */
template <typename R> DEVICE void qr_out_parts(const int64_t *w, int P) {
  const R *f0 = address<const R>(w, NX_LA_QR_OUT_F);
  R *q0 = address<R>(w, NX_LA_QR_OUT_Q);
  R *r0 = address<R>(w, NX_LA_QR_OUT_R);
  const int64_t m = uniform(w[NX_LA_QR_OUT_M]), n = uniform(w[NX_LA_QR_OUT_N]), qc = uniform(w[NX_LA_QR_OUT_QC]);
  const int64_t nq = m * qc, nr = qc * n;
  const int64_t total = (nq + nr) * uniform(w[NX_LA_QR_OUT_MATRICES]);
  const int64_t stride = uniform(w[NX_LA_QR_OUT_GROUPS]) * NX_LA_THREADS;
  const bool small = is_small(total);
  for (int64_t g = (int64_t)group_x() * NX_LA_THREADS + item(); g < total; g += stride) {
    int64_t z = g;
    const int64_t e = split(z, nq + nr, small);
    if (e < nq) {
      int64_t row = e;
      const int64_t col = split(row, qc, small);
      qr_q_at<R>(q0, z, e, row, col, nq, P);
      continue;
    }
    int64_t i = e - nq;
    const int64_t c = split(i, n, small);
    qr_r_at<R>(r0, f0, z, e - nq, i, c, m, n, nr, P);
  }
}

DEVICE void qr_out(void) {
  const int64_t *w = staged(NX_LA_QR_OUT_WORDS);
  switch (uniform(w[NX_LA_QR_OUT_FMT])) {
  case NX_LA_F32: qr_out_parts<float>(w, 1); break;
  case NX_LA_F64: qr_out_parts<double>(w, 1); break;
  case NX_LA_C64: qr_out_parts<float>(w, 2); break;
  default: qr_out_parts<double>(w, 2);
  }
}

/* Dense V of a panel, each element in turn. */
template <typename R> DEVICE void dense_v_parts(const int64_t *w, int P) {
  const R *f0 = address<const R>(w, NX_LA_DENSE_F);
  R *v0 = address<R>(w, NX_LA_DENSE_V);
  const int64_t m = uniform(w[NX_LA_DENSE_M]), n = uniform(w[NX_LA_DENSE_N]), c0 = uniform(w[NX_LA_DENSE_C0]),
                pw = uniform(w[NX_LA_DENSE_W]);
  const int64_t h = m - c0, nv = h * pw;
  const int64_t total = nv * uniform(w[NX_LA_DENSE_MATRICES]);
  const int64_t stride = uniform(w[NX_LA_DENSE_GROUPS]) * NX_LA_THREADS;
  const bool small = is_small(total);
  for (int64_t g = (int64_t)group_x() * NX_LA_THREADS + item(); g < total; g += stride) {
    int64_t z = g;
    const int64_t e = split(z, nv, small);
    int64_t r = e;
    const int64_t c = split(r, pw, small);
    dense_v_at<R>(v0, f0, z, e, r, c, m, n, c0, nv, P);
  }
}

DEVICE void dense_v(void) {
  const int64_t *w = staged(NX_LA_DENSE_WORDS);
  switch (uniform(w[NX_LA_DENSE_FMT])) {
  case NX_LA_F32: dense_v_parts<float>(w, 1); break;
  case NX_LA_F64: dense_v_parts<double>(w, 1); break;
  case NX_LA_C64: dense_v_parts<float>(w, 2); break;
  default: dense_v_parts<double>(w, 2);
  }
}

} /* namespace la */

/* Entries */

#define LA_FORMATS(name, threads, words, entry)                               \
  KERNEL SIZED(threads) void name##_f32(Words<words>) { la::entry<float>(); } \
  KERNEL SIZED(threads) void name##_f64(Words<words>) {                       \
    la::entry<double>();                                                      \
  }                                                                           \
  KERNEL SIZED(threads) void name##_c64(Words<words>) {                       \
    la::entry<cf>();                                                     \
  }                                                                           \
  KERNEL SIZED(threads) void name##_c128(Words<words>) {                      \
    la::entry<cd>();                                                    \
  }

LA_FORMATS(la_trsm, NX_LA_TRSM_THREADS, NX_LA_TRSM_WORDS, trsm)
LA_FORMATS(la_lu_panel, NX_LA_THREADS, NX_LA_PANEL_WORDS, lu_panel)
LA_FORMATS(la_chol, NX_LA_THREADS, NX_LA_CHOL_WORDS, chol)
LA_FORMATS(la_qr_panel, NX_LA_THREADS, NX_LA_QR_WORDS, qr_panel)

#define LA_ONE(name, words, entry)                                            \
  KERNEL SIZED(NX_LA_THREADS) void name(Words<words>) { la::entry(); }

LA_ONE(la_gather, NX_LA_GATHER_WORDS, gather)
LA_ONE(la_chol_finish, NX_LA_FINISH_WORDS, chol_finish)
LA_ONE(la_diag_zero, NX_LA_DIAG_WORDS, diag_zero)
LA_ONE(la_nan_where, NX_LA_DIAG_WORDS, nan_where)
LA_ONE(la_qr_out, NX_LA_QR_OUT_WORDS, qr_out)
LA_ONE(la_dense_v, NX_LA_DENSE_WORDS, dense_v)
LA_ONE(la_iota, NX_LA_IOTA_WORDS, iota)
