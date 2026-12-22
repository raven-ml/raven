/*---------------------------------------------------------------------------
   Copyright (c) 2026 The Raven authors. All rights reserved.
   SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*/

/* The spectral routines' steps: eigh, svd and eig, batched, at float32
   and complex64 (kernels.h, Spectral routines). The host plans them,
   with the contraction's products between them.

   sp_jacobi.h: both extents at most 32, a matrix in threadgroup memory:
     two-sided cyclic Jacobi (eigh), one-sided (svd).
   sp_tridiag.h, sp_stedc.h: eigh past it, xHETRD's blocked
     tridiagonalisation, then divide and conquer (xSTEDC, leaves of 32 by
     the Jacobi kernel) or, for values alone, bisection.
   sp_bd.h: svd past it, bidiagonalisation (xGEBRD), then on the
     Golub-Kahan tridiagonal sp_stedc.h's bisection or, with vectors, its
     divide and conquer.
   sp_eig.h: eig, balancing, Hessenberg, Schur by QR (xLAHQR) and back
     substitution (xTREVC3).

   Each entry reads its step's parameters from its words, a struct at
   buffer 0 whose fields kernels.h's enumerations index.

   This follows nx.amd's spectral.hip. */

#include "sp_bd.h"
#include "sp_eig.h"
#include "sp_jacobi.h"
#include "sp_stedc.h"
#include "sp_tridiag.h"

/* Words */

struct sp_eigh_jacobi_words {
  device const uchar *a;
  device float *w;
  device uchar *v;
  long nb, n, per, sweeps, first, count;
};
NX_FIELD(sp_eigh_jacobi_words, a, NX_SP_EIGH_JACOBI_A);
NX_FIELD(sp_eigh_jacobi_words, w, NX_SP_EIGH_JACOBI_W);
NX_FIELD(sp_eigh_jacobi_words, v, NX_SP_EIGH_JACOBI_V);
NX_FIELD(sp_eigh_jacobi_words, nb, NX_SP_EIGH_JACOBI_NB);
NX_FIELD(sp_eigh_jacobi_words, n, NX_SP_EIGH_JACOBI_N);
NX_FIELD(sp_eigh_jacobi_words, per, NX_SP_EIGH_JACOBI_PER);
NX_FIELD(sp_eigh_jacobi_words, sweeps, NX_SP_EIGH_JACOBI_SWEEPS);
NX_FIELD(sp_eigh_jacobi_words, first, NX_SP_EIGH_JACOBI_FIRST);
NX_FIELD(sp_eigh_jacobi_words, count, NX_SP_EIGH_JACOBI_COUNT);
NX_SIZE(sp_eigh_jacobi_words, NX_SP_EIGH_JACOBI_WORDS);

struct sp_svd_jacobi_words {
  device const uchar *a;
  device float *s;
  device uchar *u, *vh;
  long nb, m, n, uc, vr, per, span, sweeps, first, count;
};
NX_FIELD(sp_svd_jacobi_words, a, NX_SP_SVD_JACOBI_A);
NX_FIELD(sp_svd_jacobi_words, s, NX_SP_SVD_JACOBI_S);
NX_FIELD(sp_svd_jacobi_words, u, NX_SP_SVD_JACOBI_U);
NX_FIELD(sp_svd_jacobi_words, vh, NX_SP_SVD_JACOBI_VH);
NX_FIELD(sp_svd_jacobi_words, nb, NX_SP_SVD_JACOBI_NB);
NX_FIELD(sp_svd_jacobi_words, m, NX_SP_SVD_JACOBI_M);
NX_FIELD(sp_svd_jacobi_words, n, NX_SP_SVD_JACOBI_N);
NX_FIELD(sp_svd_jacobi_words, uc, NX_SP_SVD_JACOBI_UC);
NX_FIELD(sp_svd_jacobi_words, vr, NX_SP_SVD_JACOBI_VR);
NX_FIELD(sp_svd_jacobi_words, per, NX_SP_SVD_JACOBI_PER);
NX_FIELD(sp_svd_jacobi_words, span, NX_SP_SVD_JACOBI_SPAN);
NX_FIELD(sp_svd_jacobi_words, sweeps, NX_SP_SVD_JACOBI_SWEEPS);
NX_FIELD(sp_svd_jacobi_words, first, NX_SP_SVD_JACOBI_FIRST);
NX_FIELD(sp_svd_jacobi_words, count, NX_SP_SVD_JACOBI_COUNT);
NX_SIZE(sp_svd_jacobi_words, NX_SP_SVD_JACOBI_WORDS);

struct sp_td_stage_words {
  device const float *src;
  device uchar *ws;
  long n, parts, per, phase, du, dn, first, count;
};
NX_FIELD(sp_td_stage_words, src, NX_SP_TD_STAGE_SRC);
NX_FIELD(sp_td_stage_words, ws, NX_SP_TD_STAGE_WS);
NX_FIELD(sp_td_stage_words, n, NX_SP_TD_STAGE_N);
NX_FIELD(sp_td_stage_words, parts, NX_SP_TD_STAGE_PARTS);
NX_FIELD(sp_td_stage_words, per, NX_SP_TD_STAGE_PER);
NX_FIELD(sp_td_stage_words, phase, NX_SP_TD_STAGE_PHASE);
NX_FIELD(sp_td_stage_words, du, NX_SP_TD_STAGE_DU);
NX_FIELD(sp_td_stage_words, dn, NX_SP_TD_STAGE_DN);
NX_FIELD(sp_td_stage_words, first, NX_SP_TD_STAGE_FIRST);
NX_FIELD(sp_td_stage_words, count, NX_SP_TD_STAGE_COUNT);
NX_SIZE(sp_td_stage_words, NX_SP_TD_STAGE_WORDS);

struct sp_td_step_words {
  device uchar *ws;
  long n, j0, nbk, i, per, first, count;
};
NX_FIELD(sp_td_step_words, ws, NX_SP_TD_STEP_WS);
NX_FIELD(sp_td_step_words, n, NX_SP_TD_STEP_N);
NX_FIELD(sp_td_step_words, j0, NX_SP_TD_STEP_J0);
NX_FIELD(sp_td_step_words, nbk, NX_SP_TD_STEP_NBK);
NX_FIELD(sp_td_step_words, i, NX_SP_TD_STEP_I);
NX_FIELD(sp_td_step_words, per, NX_SP_TD_STEP_PER);
NX_FIELD(sp_td_step_words, first, NX_SP_TD_STEP_FIRST);
NX_FIELD(sp_td_step_words, count, NX_SP_TD_STEP_COUNT);
NX_SIZE(sp_td_step_words, NX_SP_TD_STEP_WORDS);

struct sp_td_hemv_words {
  device uchar *ws;
  long n, c, i, parts, per, first, count;
};
NX_FIELD(sp_td_hemv_words, ws, NX_SP_TD_HEMV_WS);
NX_FIELD(sp_td_hemv_words, n, NX_SP_TD_HEMV_N);
NX_FIELD(sp_td_hemv_words, c, NX_SP_TD_HEMV_C);
NX_FIELD(sp_td_hemv_words, i, NX_SP_TD_HEMV_I);
NX_FIELD(sp_td_hemv_words, parts, NX_SP_TD_HEMV_PARTS);
NX_FIELD(sp_td_hemv_words, per, NX_SP_TD_HEMV_PER);
NX_FIELD(sp_td_hemv_words, first, NX_SP_TD_HEMV_FIRST);
NX_FIELD(sp_td_hemv_words, count, NX_SP_TD_HEMV_COUNT);
NX_SIZE(sp_td_hemv_words, NX_SP_TD_HEMV_WORDS);

struct sp_td_diag_words {
  device uchar *ws;
  long n, parts, per, first, count;
};
NX_FIELD(sp_td_diag_words, ws, NX_SP_TD_DIAG_WS);
NX_FIELD(sp_td_diag_words, n, NX_SP_TD_DIAG_N);
NX_FIELD(sp_td_diag_words, parts, NX_SP_TD_DIAG_PARTS);
NX_FIELD(sp_td_diag_words, per, NX_SP_TD_DIAG_PER);
NX_FIELD(sp_td_diag_words, first, NX_SP_TD_DIAG_FIRST);
NX_FIELD(sp_td_diag_words, count, NX_SP_TD_DIAG_COUNT);
NX_SIZE(sp_td_diag_words, NX_SP_TD_DIAG_WORDS);

struct sp_td_vcopy_words {
  device uchar *ws;
  long n, j0, nbk, parts, per, first, count;
};
NX_FIELD(sp_td_vcopy_words, ws, NX_SP_TD_VCOPY_WS);
NX_FIELD(sp_td_vcopy_words, n, NX_SP_TD_VCOPY_N);
NX_FIELD(sp_td_vcopy_words, j0, NX_SP_TD_VCOPY_J0);
NX_FIELD(sp_td_vcopy_words, nbk, NX_SP_TD_VCOPY_NBK);
NX_FIELD(sp_td_vcopy_words, parts, NX_SP_TD_VCOPY_PARTS);
NX_FIELD(sp_td_vcopy_words, per, NX_SP_TD_VCOPY_PER);
NX_FIELD(sp_td_vcopy_words, first, NX_SP_TD_VCOPY_FIRST);
NX_FIELD(sp_td_vcopy_words, count, NX_SP_TD_VCOPY_COUNT);
NX_SIZE(sp_td_vcopy_words, NX_SP_TD_VCOPY_WORDS);

struct sp_td_zinit_words {
  device const float *q;
  device float *z;
  long qs, n, parts, first, count;
};
NX_FIELD(sp_td_zinit_words, q, NX_SP_TD_ZINIT_Q);
NX_FIELD(sp_td_zinit_words, z, NX_SP_TD_ZINIT_Z);
NX_FIELD(sp_td_zinit_words, qs, NX_SP_TD_ZINIT_QS);
NX_FIELD(sp_td_zinit_words, n, NX_SP_TD_ZINIT_N);
NX_FIELD(sp_td_zinit_words, parts, NX_SP_TD_ZINIT_PARTS);
NX_FIELD(sp_td_zinit_words, first, NX_SP_TD_ZINIT_FIRST);
NX_FIELD(sp_td_zinit_words, count, NX_SP_TD_ZINIT_COUNT);
NX_SIZE(sp_td_zinit_words, NX_SP_TD_ZINIT_WORDS);

struct sp_td_out_words {
  device uchar *ws;
  device const float *d;
  device const int *dcx;
  device const float *z;
  device float *w, *v;
  long ds, es, n, parts, per, first, count;
};
NX_FIELD(sp_td_out_words, ws, NX_SP_TD_OUT_WS);
NX_FIELD(sp_td_out_words, d, NX_SP_TD_OUT_D);
NX_FIELD(sp_td_out_words, dcx, NX_SP_TD_OUT_DCX);
NX_FIELD(sp_td_out_words, z, NX_SP_TD_OUT_Z);
NX_FIELD(sp_td_out_words, w, NX_SP_TD_OUT_W);
NX_FIELD(sp_td_out_words, v, NX_SP_TD_OUT_V);
NX_FIELD(sp_td_out_words, ds, NX_SP_TD_OUT_DS);
NX_FIELD(sp_td_out_words, es, NX_SP_TD_OUT_ES);
NX_FIELD(sp_td_out_words, n, NX_SP_TD_OUT_N);
NX_FIELD(sp_td_out_words, parts, NX_SP_TD_OUT_PARTS);
NX_FIELD(sp_td_out_words, per, NX_SP_TD_OUT_PER);
NX_FIELD(sp_td_out_words, first, NX_SP_TD_OUT_FIRST);
NX_FIELD(sp_td_out_words, count, NX_SP_TD_OUT_COUNT);
NX_SIZE(sp_td_out_words, NX_SP_TD_OUT_WORDS);

struct sp_dc_leaves_words {
  device uchar *ws;
  device const float *d, *e;
  device float *full, *tail;
  long stride, n, per, first, count;
};
NX_FIELD(sp_dc_leaves_words, ws, NX_SP_DC_LEAVES_WS);
NX_FIELD(sp_dc_leaves_words, d, NX_SP_DC_LEAVES_D);
NX_FIELD(sp_dc_leaves_words, e, NX_SP_DC_LEAVES_E);
NX_FIELD(sp_dc_leaves_words, full, NX_SP_DC_LEAVES_FULL);
NX_FIELD(sp_dc_leaves_words, tail, NX_SP_DC_LEAVES_TAIL);
NX_FIELD(sp_dc_leaves_words, stride, NX_SP_DC_LEAVES_STRIDE);
NX_FIELD(sp_dc_leaves_words, n, NX_SP_DC_LEAVES_N);
NX_FIELD(sp_dc_leaves_words, per, NX_SP_DC_LEAVES_PER);
NX_FIELD(sp_dc_leaves_words, first, NX_SP_DC_LEAVES_FIRST);
NX_FIELD(sp_dc_leaves_words, count, NX_SP_DC_LEAVES_COUNT);
NX_SIZE(sp_dc_leaves_words, NX_SP_DC_LEAVES_WORDS);

struct sp_dc_scatter_words {
  device uchar *ws;
  device const float *wf, *vf, *wt, *vt;
  long n, per, first, count;
};
NX_FIELD(sp_dc_scatter_words, ws, NX_SP_DC_SCATTER_WS);
NX_FIELD(sp_dc_scatter_words, wf, NX_SP_DC_SCATTER_WF);
NX_FIELD(sp_dc_scatter_words, vf, NX_SP_DC_SCATTER_VF);
NX_FIELD(sp_dc_scatter_words, wt, NX_SP_DC_SCATTER_WT);
NX_FIELD(sp_dc_scatter_words, vt, NX_SP_DC_SCATTER_VT);
NX_FIELD(sp_dc_scatter_words, n, NX_SP_DC_SCATTER_N);
NX_FIELD(sp_dc_scatter_words, per, NX_SP_DC_SCATTER_PER);
NX_FIELD(sp_dc_scatter_words, first, NX_SP_DC_SCATTER_FIRST);
NX_FIELD(sp_dc_scatter_words, count, NX_SP_DC_SCATTER_COUNT);
NX_SIZE(sp_dc_scatter_words, NX_SP_DC_SCATTER_WORDS);

struct sp_merge_words {
  device uchar *ws;
  long n, lev, per, tx, ty, du, dr, first, count;
};
NX_FIELD(sp_merge_words, ws, NX_SP_MERGE_WS);
NX_FIELD(sp_merge_words, n, NX_SP_MERGE_N);
NX_FIELD(sp_merge_words, lev, NX_SP_MERGE_LEV);
NX_FIELD(sp_merge_words, per, NX_SP_MERGE_PER);
NX_FIELD(sp_merge_words, tx, NX_SP_MERGE_TX);
NX_FIELD(sp_merge_words, ty, NX_SP_MERGE_TY);
NX_FIELD(sp_merge_words, du, NX_SP_MERGE_DU);
NX_FIELD(sp_merge_words, dr, NX_SP_MERGE_DR);
NX_FIELD(sp_merge_words, first, NX_SP_MERGE_FIRST);
NX_FIELD(sp_merge_words, count, NX_SP_MERGE_COUNT);
NX_SIZE(sp_merge_words, NX_SP_MERGE_WORDS);

struct sp_dc_deflate_words {
  device uchar *ws;
  long n, lev, per, q, du, first, count;
};
NX_FIELD(sp_dc_deflate_words, ws, NX_SP_DC_DEFLATE_WS);
NX_FIELD(sp_dc_deflate_words, n, NX_SP_DC_DEFLATE_N);
NX_FIELD(sp_dc_deflate_words, lev, NX_SP_DC_DEFLATE_LEV);
NX_FIELD(sp_dc_deflate_words, per, NX_SP_DC_DEFLATE_PER);
NX_FIELD(sp_dc_deflate_words, q, NX_SP_DC_DEFLATE_Q);
NX_FIELD(sp_dc_deflate_words, du, NX_SP_DC_DEFLATE_DU);
NX_FIELD(sp_dc_deflate_words, first, NX_SP_DC_DEFLATE_FIRST);
NX_FIELD(sp_dc_deflate_words, count, NX_SP_DC_DEFLATE_COUNT);
NX_SIZE(sp_dc_deflate_words, NX_SP_DC_DEFLATE_WORDS);

struct sp_dc_secular_words {
  device uchar *ws;
  long n, lev, phase, steps, per, q, start, first, count;
};
NX_FIELD(sp_dc_secular_words, ws, NX_SP_DC_SECULAR_WS);
NX_FIELD(sp_dc_secular_words, n, NX_SP_DC_SECULAR_N);
NX_FIELD(sp_dc_secular_words, lev, NX_SP_DC_SECULAR_LEV);
NX_FIELD(sp_dc_secular_words, phase, NX_SP_DC_SECULAR_PHASE);
NX_FIELD(sp_dc_secular_words, steps, NX_SP_DC_SECULAR_STEPS);
NX_FIELD(sp_dc_secular_words, per, NX_SP_DC_SECULAR_PER);
NX_FIELD(sp_dc_secular_words, q, NX_SP_DC_SECULAR_Q);
NX_FIELD(sp_dc_secular_words, start, NX_SP_DC_SECULAR_START);
NX_FIELD(sp_dc_secular_words, first, NX_SP_DC_SECULAR_FIRST);
NX_FIELD(sp_dc_secular_words, count, NX_SP_DC_SECULAR_COUNT);
NX_SIZE(sp_dc_secular_words, NX_SP_DC_SECULAR_WORDS);

struct sp_larft_words {
  device uchar *tm;
  device const uchar *g, *tau;
  long nbk, parts, ldt, conj, tper, gper, tauper, first, count;
};
NX_FIELD(sp_larft_words, tm, NX_SP_LARFT_TM);
NX_FIELD(sp_larft_words, g, NX_SP_LARFT_G);
NX_FIELD(sp_larft_words, tau, NX_SP_LARFT_TAU);
NX_FIELD(sp_larft_words, nbk, NX_SP_LARFT_NBK);
NX_FIELD(sp_larft_words, parts, NX_SP_LARFT_PARTS);
NX_FIELD(sp_larft_words, ldt, NX_SP_LARFT_LDT);
NX_FIELD(sp_larft_words, conj, NX_SP_LARFT_CONJ);
NX_FIELD(sp_larft_words, tper, NX_SP_LARFT_TPER);
NX_FIELD(sp_larft_words, gper, NX_SP_LARFT_GPER);
NX_FIELD(sp_larft_words, tauper, NX_SP_LARFT_TAUPER);
NX_FIELD(sp_larft_words, first, NX_SP_LARFT_FIRST);
NX_FIELD(sp_larft_words, count, NX_SP_LARFT_COUNT);
NX_SIZE(sp_larft_words, NX_SP_LARFT_WORDS);

struct sp_tri_bounds_words {
  device const float *d, *e;
  device float *bd;
  long stride, n, first, count;
};
NX_FIELD(sp_tri_bounds_words, d, NX_SP_TRI_BOUNDS_D);
NX_FIELD(sp_tri_bounds_words, e, NX_SP_TRI_BOUNDS_E);
NX_FIELD(sp_tri_bounds_words, bd, NX_SP_TRI_BOUNDS_BD);
NX_FIELD(sp_tri_bounds_words, stride, NX_SP_TRI_BOUNDS_STRIDE);
NX_FIELD(sp_tri_bounds_words, n, NX_SP_TRI_BOUNDS_N);
NX_FIELD(sp_tri_bounds_words, first, NX_SP_TRI_BOUNDS_FIRST);
NX_FIELD(sp_tri_bounds_words, count, NX_SP_TRI_BOUNDS_COUNT);
NX_SIZE(sp_tri_bounds_words, NX_SP_TRI_BOUNDS_WORDS);

struct sp_tri_bisect_words {
  device const float *d, *e, *bd;
  device int *st;
  device float *w;
  long stride, n, i0, cnt, q, start, first, count;
};
NX_FIELD(sp_tri_bisect_words, d, NX_SP_TRI_BISECT_D);
NX_FIELD(sp_tri_bisect_words, e, NX_SP_TRI_BISECT_E);
NX_FIELD(sp_tri_bisect_words, bd, NX_SP_TRI_BISECT_BD);
NX_FIELD(sp_tri_bisect_words, st, NX_SP_TRI_BISECT_ST);
NX_FIELD(sp_tri_bisect_words, w, NX_SP_TRI_BISECT_W);
NX_FIELD(sp_tri_bisect_words, stride, NX_SP_TRI_BISECT_STRIDE);
NX_FIELD(sp_tri_bisect_words, n, NX_SP_TRI_BISECT_N);
NX_FIELD(sp_tri_bisect_words, i0, NX_SP_TRI_BISECT_I0);
NX_FIELD(sp_tri_bisect_words, cnt, NX_SP_TRI_BISECT_CNT);
NX_FIELD(sp_tri_bisect_words, q, NX_SP_TRI_BISECT_Q);
NX_FIELD(sp_tri_bisect_words, start, NX_SP_TRI_BISECT_START);
NX_FIELD(sp_tri_bisect_words, first, NX_SP_TRI_BISECT_FIRST);
NX_FIELD(sp_tri_bisect_words, count, NX_SP_TRI_BISECT_COUNT);
NX_SIZE(sp_tri_bisect_words, NX_SP_TRI_BISECT_WORDS);

struct sp_eye_words {
  device float *x;
  long r, c, parts, first, count;
};
NX_FIELD(sp_eye_words, x, NX_SP_EYE_X);
NX_FIELD(sp_eye_words, r, NX_SP_EYE_R);
NX_FIELD(sp_eye_words, c, NX_SP_EYE_C);
NX_FIELD(sp_eye_words, parts, NX_SP_EYE_PARTS);
NX_FIELD(sp_eye_words, first, NX_SP_EYE_FIRST);
NX_FIELD(sp_eye_words, count, NX_SP_EYE_COUNT);
NX_SIZE(sp_eye_words, NX_SP_EYE_WORDS);

NX_FIELD(bd_layout, per, NX_SP_BDL_PER);
NX_FIELD(bd_layout, g, NX_SP_BDL_G);
NX_FIELD(bd_layout, x, NX_SP_BDL_X);
NX_FIELD(bd_layout, y, NX_SP_BDL_Y);
NX_FIELD(bd_layout, u, NX_SP_BDL_U);
NX_FIELD(bd_layout, tauq, NX_SP_BDL_TAUQ);
NX_FIELD(bd_layout, taup, NX_SP_BDL_TAUP);
NX_FIELD(bd_layout, d, NX_SP_BDL_D);
NX_FIELD(bd_layout, e, NX_SP_BDL_E);
NX_FIELD(bd_layout, tt, NX_SP_BDL_TT);
NX_FIELD(bd_layout, parts, NX_SP_BDL_PARTS);
NX_SIZE(bd_layout, NX_SP_BDL_WORDS);

struct sp_bd_stage_words {
  device const float *a;
  device float *x;
  device int *st;
  long rows, cols, sb, rs, cs, parts, phase, du, dk, first, count;
};
NX_FIELD(sp_bd_stage_words, a, NX_SP_BD_STAGE_A);
NX_FIELD(sp_bd_stage_words, x, NX_SP_BD_STAGE_X);
NX_FIELD(sp_bd_stage_words, st, NX_SP_BD_STAGE_ST);
NX_FIELD(sp_bd_stage_words, rows, NX_SP_BD_STAGE_ROWS);
NX_FIELD(sp_bd_stage_words, cols, NX_SP_BD_STAGE_COLS);
NX_FIELD(sp_bd_stage_words, sb, NX_SP_BD_STAGE_SB);
NX_FIELD(sp_bd_stage_words, rs, NX_SP_BD_STAGE_RS);
NX_FIELD(sp_bd_stage_words, cs, NX_SP_BD_STAGE_CS);
NX_FIELD(sp_bd_stage_words, parts, NX_SP_BD_STAGE_PARTS);
NX_FIELD(sp_bd_stage_words, phase, NX_SP_BD_STAGE_PHASE);
NX_FIELD(sp_bd_stage_words, du, NX_SP_BD_STAGE_DU);
NX_FIELD(sp_bd_stage_words, dk, NX_SP_BD_STAGE_DK);
NX_FIELD(sp_bd_stage_words, first, NX_SP_BD_STAGE_FIRST);
NX_FIELD(sp_bd_stage_words, count, NX_SP_BD_STAGE_COUNT);
NX_SIZE(sp_bd_stage_words, NX_SP_BD_STAGE_WORDS);

struct sp_bd_triu_words {
  device const float *f;
  device float *x;
  long M, K, sb, rs, cs, parts, du, dk, first, count;
};
NX_FIELD(sp_bd_triu_words, f, NX_SP_BD_TRIU_F);
NX_FIELD(sp_bd_triu_words, x, NX_SP_BD_TRIU_X);
NX_FIELD(sp_bd_triu_words, M, NX_SP_BD_TRIU_M);
NX_FIELD(sp_bd_triu_words, K, NX_SP_BD_TRIU_K);
NX_FIELD(sp_bd_triu_words, sb, NX_SP_BD_TRIU_SB);
NX_FIELD(sp_bd_triu_words, rs, NX_SP_BD_TRIU_RS);
NX_FIELD(sp_bd_triu_words, cs, NX_SP_BD_TRIU_CS);
NX_FIELD(sp_bd_triu_words, parts, NX_SP_BD_TRIU_PARTS);
NX_FIELD(sp_bd_triu_words, du, NX_SP_BD_TRIU_DU);
NX_FIELD(sp_bd_triu_words, dk, NX_SP_BD_TRIU_DK);
NX_FIELD(sp_bd_triu_words, first, NX_SP_BD_TRIU_FIRST);
NX_FIELD(sp_bd_triu_words, count, NX_SP_BD_TRIU_COUNT);
NX_SIZE(sp_bd_triu_words, NX_SP_BD_TRIU_WORDS);

struct sp_bd_lift_words {
  device const float *z, *s, *r;
  device float *x;
  long K, rows, cols, sb, rs, cs, zparts, parts, du, dc, first, count;
};
NX_FIELD(sp_bd_lift_words, z, NX_SP_BD_LIFT_Z);
NX_FIELD(sp_bd_lift_words, s, NX_SP_BD_LIFT_S);
NX_FIELD(sp_bd_lift_words, r, NX_SP_BD_LIFT_R);
NX_FIELD(sp_bd_lift_words, x, NX_SP_BD_LIFT_X);
NX_FIELD(sp_bd_lift_words, K, NX_SP_BD_LIFT_K);
NX_FIELD(sp_bd_lift_words, rows, NX_SP_BD_LIFT_ROWS);
NX_FIELD(sp_bd_lift_words, cols, NX_SP_BD_LIFT_COLS);
NX_FIELD(sp_bd_lift_words, sb, NX_SP_BD_LIFT_SB);
NX_FIELD(sp_bd_lift_words, rs, NX_SP_BD_LIFT_RS);
NX_FIELD(sp_bd_lift_words, cs, NX_SP_BD_LIFT_CS);
NX_FIELD(sp_bd_lift_words, zparts, NX_SP_BD_LIFT_ZPARTS);
NX_FIELD(sp_bd_lift_words, parts, NX_SP_BD_LIFT_PARTS);
NX_FIELD(sp_bd_lift_words, du, NX_SP_BD_LIFT_DU);
NX_FIELD(sp_bd_lift_words, dc, NX_SP_BD_LIFT_DC);
NX_FIELD(sp_bd_lift_words, first, NX_SP_BD_LIFT_FIRST);
NX_FIELD(sp_bd_lift_words, count, NX_SP_BD_LIFT_COUNT);
NX_SIZE(sp_bd_lift_words, NX_SP_BD_LIFT_WORDS);

struct sp_bd_col_words {
  device uchar *ws;
  device int *st;
  long K, j0, nbk, i;
  bd_layout l;
  long first, count;
};
NX_FIELD(sp_bd_col_words, ws, NX_SP_BD_COL_WS);
NX_FIELD(sp_bd_col_words, st, NX_SP_BD_COL_ST);
NX_FIELD(sp_bd_col_words, K, NX_SP_BD_COL_K);
NX_FIELD(sp_bd_col_words, j0, NX_SP_BD_COL_J0);
NX_FIELD(sp_bd_col_words, nbk, NX_SP_BD_COL_NBK);
NX_FIELD(sp_bd_col_words, i, NX_SP_BD_COL_I);
NX_FIELD(sp_bd_col_words, l, NX_SP_BD_COL_LAYOUT);
NX_FIELD(sp_bd_col_words, first, NX_SP_BD_COL_FIRST);
NX_FIELD(sp_bd_col_words, count, NX_SP_BD_COL_COUNT);
NX_SIZE(sp_bd_col_words, NX_SP_BD_COL_WORDS);

struct sp_bd_tgk_words {
  device uchar *ws;
  device float *dt, *et;
  long K;
  bd_layout l;
  long first, count;
};
NX_FIELD(sp_bd_tgk_words, ws, NX_SP_BD_TGK_WS);
NX_FIELD(sp_bd_tgk_words, dt, NX_SP_BD_TGK_DT);
NX_FIELD(sp_bd_tgk_words, et, NX_SP_BD_TGK_ET);
NX_FIELD(sp_bd_tgk_words, K, NX_SP_BD_TGK_K);
NX_FIELD(sp_bd_tgk_words, l, NX_SP_BD_TGK_LAYOUT);
NX_FIELD(sp_bd_tgk_words, first, NX_SP_BD_TGK_FIRST);
NX_FIELD(sp_bd_tgk_words, count, NX_SP_BD_TGK_COUNT);
NX_SIZE(sp_bd_tgk_words, NX_SP_BD_TGK_WORDS);

struct sp_bd_halves_words {
  device const float *q;
  device float *h;
  long qs, nb, K, du, dk, first, count;
};
NX_FIELD(sp_bd_halves_words, q, NX_SP_BD_HALVES_Q);
NX_FIELD(sp_bd_halves_words, h, NX_SP_BD_HALVES_H);
NX_FIELD(sp_bd_halves_words, qs, NX_SP_BD_HALVES_QS);
NX_FIELD(sp_bd_halves_words, nb, NX_SP_BD_HALVES_NB);
NX_FIELD(sp_bd_halves_words, K, NX_SP_BD_HALVES_K);
NX_FIELD(sp_bd_halves_words, du, NX_SP_BD_HALVES_DU);
NX_FIELD(sp_bd_halves_words, dk, NX_SP_BD_HALVES_DK);
NX_FIELD(sp_bd_halves_words, first, NX_SP_BD_HALVES_FIRST);
NX_FIELD(sp_bd_halves_words, count, NX_SP_BD_HALVES_COUNT);
NX_SIZE(sp_bd_halves_words, NX_SP_BD_HALVES_WORDS);

struct sp_bd_values_words {
  device const float *lam;
  device const int *st, *dcx;
  device float *s;
  long K, stride, es, at, step, first, count;
};
NX_FIELD(sp_bd_values_words, lam, NX_SP_BD_VALUES_LAM);
NX_FIELD(sp_bd_values_words, st, NX_SP_BD_VALUES_ST);
NX_FIELD(sp_bd_values_words, dcx, NX_SP_BD_VALUES_DCX);
NX_FIELD(sp_bd_values_words, s, NX_SP_BD_VALUES_S);
NX_FIELD(sp_bd_values_words, K, NX_SP_BD_VALUES_K);
NX_FIELD(sp_bd_values_words, stride, NX_SP_BD_VALUES_STRIDE);
NX_FIELD(sp_bd_values_words, es, NX_SP_BD_VALUES_ES);
NX_FIELD(sp_bd_values_words, at, NX_SP_BD_VALUES_AT);
NX_FIELD(sp_bd_values_words, step, NX_SP_BD_VALUES_STEP);
NX_FIELD(sp_bd_values_words, first, NX_SP_BD_VALUES_FIRST);
NX_FIELD(sp_bd_values_words, count, NX_SP_BD_VALUES_COUNT);
NX_SIZE(sp_bd_values_words, NX_SP_BD_VALUES_WORDS);

struct sp_eig_words {
  device const uchar *a;
  device float *w;
  device float *v;
  device uchar *ws;
  long n, from, to, itq, q, parts, per, passes, ms_sweeps, ms_shifts,
      epoch, window, allow, win, aed, pos, row, step, col, first, count;
  device int *ends;
};
NX_FIELD(sp_eig_words, a, NX_SP_EIG_A);
NX_FIELD(sp_eig_words, w, NX_SP_EIG_W);
NX_FIELD(sp_eig_words, v, NX_SP_EIG_V);
NX_FIELD(sp_eig_words, ws, NX_SP_EIG_WS);
NX_FIELD(sp_eig_words, n, NX_SP_EIG_N);
NX_FIELD(sp_eig_words, from, NX_SP_EIG_FROM);
NX_FIELD(sp_eig_words, to, NX_SP_EIG_TO);
NX_FIELD(sp_eig_words, itq, NX_SP_EIG_ITQ);
NX_FIELD(sp_eig_words, q, NX_SP_EIG_Q);
NX_FIELD(sp_eig_words, parts, NX_SP_EIG_PARTS);
NX_FIELD(sp_eig_words, per, NX_SP_EIG_PER);
NX_FIELD(sp_eig_words, passes, NX_SP_EIG_PASSES);
NX_FIELD(sp_eig_words, ms_sweeps, NX_SP_EIG_MS_SWEEPS);
NX_FIELD(sp_eig_words, ms_shifts, NX_SP_EIG_MS_SHIFTS);
NX_FIELD(sp_eig_words, epoch, NX_SP_EIG_EPOCH);
NX_FIELD(sp_eig_words, window, NX_SP_EIG_WINDOW);
NX_FIELD(sp_eig_words, allow, NX_SP_EIG_ALLOW);
NX_FIELD(sp_eig_words, win, NX_SP_EIG_WIN);
NX_FIELD(sp_eig_words, aed, NX_SP_EIG_AED);
NX_FIELD(sp_eig_words, pos, NX_SP_EIG_POS);
NX_FIELD(sp_eig_words, row, NX_SP_EIG_ROW);
NX_FIELD(sp_eig_words, step, NX_SP_EIG_STEP);
NX_FIELD(sp_eig_words, col, NX_SP_EIG_COL);
NX_FIELD(sp_eig_words, first, NX_SP_EIG_FIRST);
NX_FIELD(sp_eig_words, count, NX_SP_EIG_COUNT);
NX_FIELD(sp_eig_words, ends, NX_SP_EIG_ENDS);
NX_SIZE(sp_eig_words, NX_SP_EIG_WORDS);

/* Entries */

/* A kernel's arguments: its words, its threadgroup memory, and its
   group's place in a one-dimensional grid. */
#define SP_ARGS(words)                                                        \
  constant words &w [[buffer(0)]], threadgroup uchar *lds [[threadgroup(0)]], \
      uint gx [[threadgroup_position_in_grid]],                               \
      uint ngx [[threadgroups_per_grid]],                                     \
      uint item [[thread_index_in_threadgroup]],                              \
      uint nthr [[threads_per_threadgroup]]

/* The group's place: its meeting's word is the first of its memory. */
#define SP_GRP sp::grp{int(item), int(nthr), (threadgroup int *)lds}

#define SP_UNITS long(gx), long(ngx)

NX_KERNEL(NX_SP_THREADS)
void sp_eigh_jacobi_f32(SP_ARGS(sp_eigh_jacobi_words)) {
  sp::eigh_jacobi<float>(SP_GRP, SP_UNITS, lds, (device const float *)w.a, w.w,
                         (device float *)w.v, w.nb, int(w.n), int(w.per),
                         int(w.sweeps), w.first, w.count);
}

NX_KERNEL(NX_SP_THREADS)
void sp_eigh_jacobi_c64(SP_ARGS(sp_eigh_jacobi_words)) {
  sp::eigh_jacobi<sp::cf>(SP_GRP, SP_UNITS, lds, (device const sp::cf *)w.a,
                          w.w, (device sp::cf *)w.v, w.nb, int(w.n),
                          int(w.per), int(w.sweeps), w.first, w.count);
}

NX_KERNEL(NX_SP_THREADS)
void sp_svd_jacobi_f32(SP_ARGS(sp_svd_jacobi_words)) {
  sp::svd_jacobi<float>(SP_GRP, SP_UNITS, lds, (device const float *)w.a, w.s,
                        (device float *)w.u, (device float *)w.vh, w.nb,
                        int(w.m), int(w.n), int(w.uc), int(w.vr), int(w.per),
                        ulong(w.span), int(w.sweeps), w.first, w.count);
}

NX_KERNEL(NX_SP_THREADS)
void sp_svd_jacobi_c64(SP_ARGS(sp_svd_jacobi_words)) {
  sp::svd_jacobi<sp::cf>(SP_GRP, SP_UNITS, lds, (device const sp::cf *)w.a,
                         w.s, (device sp::cf *)w.u, (device sp::cf *)w.vh,
                         w.nb, int(w.m), int(w.n), int(w.uc), int(w.vr),
                         int(w.per), ulong(w.span), int(w.sweeps), w.first,
                         w.count);
}

NX_KERNEL(NX_SP_THREADS) void sp_td_stage(SP_ARGS(sp_td_stage_words)) {
  sp::td_stage(SP_GRP, SP_UNITS, w.src, w.ws, int(w.n), int(w.parts),
               ulong(w.per), int(w.phase), ulong(w.du), ulong(w.dn), w.first,
               w.count);
}

NX_KERNEL(NX_SP_THREADS) void sp_td_step_f32(SP_ARGS(sp_td_step_words)) {
  sp::td_step<float>(SP_GRP, SP_UNITS, lds, w.ws, int(w.n), int(w.j0),
                     int(w.nbk), int(w.i), ulong(w.per), w.first, w.count);
}

NX_KERNEL(NX_SP_THREADS) void sp_td_step_c64(SP_ARGS(sp_td_step_words)) {
  sp::td_step<sp::cf>(SP_GRP, SP_UNITS, lds, w.ws, int(w.n), int(w.j0),
                      int(w.nbk), int(w.i), ulong(w.per), w.first, w.count);
}

NX_KERNEL(NX_SP_THREADS) void sp_td_hemv(SP_ARGS(sp_td_hemv_words)) {
  if (w.parts == 1)
    sp::td_hemv<float>(SP_GRP, SP_UNITS, w.ws, int(w.n), int(w.c), int(w.i),
                       ulong(w.per), w.first, w.count);
  else
    sp::td_hemv<sp::cf>(SP_GRP, SP_UNITS, w.ws, int(w.n), int(w.c), int(w.i),
                        ulong(w.per), w.first, w.count);
}

NX_KERNEL(NX_SP_THREADS) void sp_td_diag(SP_ARGS(sp_td_diag_words)) {
  sp::td_diag(SP_GRP, SP_UNITS, w.ws, int(w.n), int(w.parts), ulong(w.per),
              w.first, w.count);
}

NX_KERNEL(NX_SP_THREADS) void sp_td_vcopy(SP_ARGS(sp_td_vcopy_words)) {
  sp::td_vcopy(SP_GRP, SP_UNITS, w.ws, int(w.n), int(w.j0), int(w.nbk),
               int(w.parts), ulong(w.per), w.first, w.count);
}

NX_KERNEL(NX_SP_THREADS) void sp_td_zinit(SP_ARGS(sp_td_zinit_words)) {
  sp::td_zinit(SP_GRP, SP_UNITS, w.q, ulong(w.qs), w.z, int(w.n),
               int(w.parts), w.first, w.count);
}

NX_KERNEL(NX_SP_THREADS) void sp_td_out(SP_ARGS(sp_td_out_words)) {
  sp::td_out(SP_GRP, SP_UNITS, w.ws, w.d, ulong(w.ds), w.dcx, ulong(w.es), w.z,
             w.w, w.v, int(w.n), int(w.parts), ulong(w.per), w.first, w.count);
}

NX_KERNEL(NX_SP_THREADS) void sp_dc_leaves(SP_ARGS(sp_dc_leaves_words)) {
  sp::dc_leaves(SP_GRP, SP_UNITS, (threadgroup float *)lds, w.ws, w.d, w.e,
                ulong(w.stride), w.full, w.tail, int(w.n), ulong(w.per),
                w.first, w.count);
}

NX_KERNEL(NX_SP_THREADS) void sp_dc_scatter(SP_ARGS(sp_dc_scatter_words)) {
  sp::dc_scatter(SP_GRP, SP_UNITS, w.ws, w.wf, w.vf, w.wt, w.vt, int(w.n),
                 ulong(w.per), w.first, w.count);
}

NX_KERNEL(NX_SP_THREADS) void sp_dc_prepare(SP_ARGS(sp_merge_words)) {
  sp::dc_prepare(SP_GRP, SP_UNITS, w.ws, int(w.n), int(w.lev), ulong(w.per),
                 ulong(w.du), w.first, w.count);
}

NX_KERNEL(NX_SP_THREADS) void sp_dc_deflate(SP_ARGS(sp_dc_deflate_words)) {
  sp::dc_deflate(SP_GRP, SP_UNITS, w.ws, int(w.n), int(w.lev), ulong(w.per),
                 int(w.q), ulong(w.du), w.first, w.count);
}

NX_KERNEL(NX_SP_THREADS) void sp_dc_rotate(SP_ARGS(sp_merge_words)) {
  sp::dc_rotate(SP_GRP, SP_UNITS, w.ws, int(w.n), int(w.lev), ulong(w.per),
                w.first, w.count);
}

NX_KERNEL(NX_SP_THREADS) void sp_dc_rank(SP_ARGS(sp_merge_words)) {
  sp::dc_rank(SP_GRP, SP_UNITS, w.ws, int(w.n), int(w.lev), ulong(w.per),
              w.first, w.count);
}

NX_KERNEL(NX_SP_THREADS) void sp_dc_gather(SP_ARGS(sp_merge_words)) {
  sp::dc_gather(SP_GRP, SP_UNITS, w.ws, int(w.n), int(w.lev), ulong(w.per),
                ulong(w.du), ulong(w.dr), w.first, w.count);
}

NX_KERNEL(NX_SP_HALF) void sp_dc_secular(SP_ARGS(sp_dc_secular_words)) {
  sp::dc_secular(SP_GRP, SP_UNITS, w.ws, int(w.n), int(w.lev), int(w.phase),
                 int(w.steps), ulong(w.per), int(w.q), w.start != 0, w.first,
                 w.count);
}

NX_KERNEL(NX_SP_THREADS)
void sp_dc_product(constant sp_merge_words &w [[buffer(0)]],
                   threadgroup uchar *lds [[threadgroup(0)]],
                   uint3 gid [[threadgroup_position_in_grid]],
                   uint3 ngrid [[threadgroups_per_grid]],
                   uint item [[thread_index_in_threadgroup]],
                   uint3 tpg [[threads_per_threadgroup]]) {
  const uint nthr = tpg.x;
  sp::dc_product(SP_GRP, gid, ngrid, (threadgroup float *)lds, w.ws, int(w.n),
                 int(w.lev), ulong(w.per), int(w.tx), int(w.ty), w.first,
                 w.count);
}

NX_KERNEL(NX_SP_THREADS) void sp_dc_sort(SP_ARGS(sp_merge_words)) {
  sp::dc_sort(SP_GRP, SP_UNITS, w.ws, int(w.n), int(w.lev), ulong(w.per),
              ulong(w.du), w.first, w.count);
}

NX_KERNEL(NX_SP_THREADS) void sp_dc_place(SP_ARGS(sp_merge_words)) {
  sp::dc_place(SP_GRP, SP_UNITS, w.ws, int(w.n), int(w.lev), ulong(w.per),
               ulong(w.du), ulong(w.dr), w.first, w.count);
}

NX_KERNEL(NX_SP_WAVE) void sp_larft(SP_ARGS(sp_larft_words)) {
  if (w.parts == 1)
    sp::larft<float>(SP_GRP, SP_UNITS, w.tm, w.g, w.tau, w.first, w.count,
                     int(w.nbk), ulong(w.ldt), w.conj != 0, ulong(w.tper),
                     ulong(w.gper), ulong(w.tauper));
  else
    sp::larft<sp::cf>(SP_GRP, SP_UNITS, w.tm, w.g, w.tau, w.first, w.count,
                      int(w.nbk), ulong(w.ldt), w.conj != 0, ulong(w.tper),
                      ulong(w.gper), ulong(w.tauper));
}

NX_KERNEL(NX_SP_HALF) void sp_tri_bounds(SP_ARGS(sp_tri_bounds_words)) {
  sp::tri_bounds(SP_GRP, SP_UNITS, w.d, w.e, ulong(w.stride), w.bd, int(w.n),
                 w.first, w.count);
}

NX_KERNEL(NX_SP_HALF) void sp_tri_bisect(SP_ARGS(sp_tri_bisect_words)) {
  sp::tri_bisect(SP_GRP, SP_UNITS, w.d, w.e, ulong(w.stride), w.bd, w.st, w.w,
                 int(w.n), int(w.i0), int(w.cnt), int(w.q), w.start != 0,
                 w.first, w.count);
}

/* svd's bidiagonal steps */

/* x[z] = the r x c identity's first rows and columns: an svd's unitary
   factors where k = 0. */
NX_KERNEL(NX_SP_THREADS) void sp_eye(SP_ARGS(sp_eye_words)) {
  const long per = w.r * w.c;
  const bool small = sp::is_small(w.count);
  const long nt = long(nthr);
  for (long q = w.first + long(gx) * nt + item; q < w.count;
       q += long(ngx) * nt) {
    long z = q, k = sp::split(z, per, small);
    const long col = sp::split(k, w.c, small);
    w.x[q * w.parts] = float(k == col);
    if (w.parts == 2) w.x[q * w.parts + 1] = 0;
  }
}

NX_KERNEL(NX_SP_THREADS) void sp_bd_stage(SP_ARGS(sp_bd_stage_words)) {
  sp::bd_stage(SP_GRP, SP_UNITS, w.a, w.x, w.st, w.rows, w.cols, w.sb, w.rs,
               w.cs, int(w.parts), int(w.phase), ulong(w.du), ulong(w.dk),
               w.first, w.count);
}

NX_KERNEL(NX_SP_THREADS) void sp_bd_triu(SP_ARGS(sp_bd_triu_words)) {
  sp::bd_triu(SP_GRP, SP_UNITS, w.f, w.x, w.M, w.K, w.sb, w.rs, w.cs,
              int(w.parts), ulong(w.du), ulong(w.dk), w.first, w.count);
}

NX_KERNEL(NX_SP_THREADS) void sp_bd_lift(SP_ARGS(sp_bd_lift_words)) {
  sp::bd_lift(SP_GRP, SP_UNITS, w.z, w.s, w.r, w.x, w.K, w.rows, w.cols, w.sb,
              w.rs, w.cs, int(w.zparts), int(w.parts), ulong(w.du),
              ulong(w.dc), w.first, w.count);
}

#define SP_BD_COL(sfx, T)                                                    \
  NX_KERNEL(NX_SP_THREADS) void sp_bd_col_##sfx(SP_ARGS(sp_bd_col_words)) {  \
    sp::bd_col<T>(SP_GRP, SP_UNITS, lds, w.ws, w.st, int(w.K), int(w.j0),    \
                  int(w.nbk), int(w.i), w.l, w.first, w.count);              \
  }                                                                          \
  NX_KERNEL(NX_SP_THREADS) void sp_bd_row_##sfx(SP_ARGS(sp_bd_col_words)) {  \
    sp::bd_row<T>(SP_GRP, SP_UNITS, lds, w.ws, w.st, int(w.K), int(w.j0),    \
                  int(w.i), w.l, w.first, w.count);                          \
  }

SP_BD_COL(f32, float)
SP_BD_COL(c64, sp::cf)

#undef SP_BD_COL

NX_KERNEL(NX_SP_THREADS) void sp_bd_tgk(SP_ARGS(sp_bd_tgk_words)) {
  sp::bd_tgk(SP_GRP, SP_UNITS, w.ws, int(w.K), w.dt, w.et, w.l, w.first,
             w.count);
}

NX_KERNEL(NX_SP_THREADS) void sp_bd_halves(SP_ARGS(sp_bd_halves_words)) {
  sp::bd_halves(SP_GRP, SP_UNITS, w.q, ulong(w.qs), w.h, w.nb, w.K,
                ulong(w.du), ulong(w.dk), w.first, w.count);
}

NX_KERNEL(NX_SP_THREADS) void sp_bd_values(SP_ARGS(sp_bd_values_words)) {
  sp::bd_values(SP_GRP, SP_UNITS, w.lam, ulong(w.stride), w.st, w.dcx,
                ulong(w.es), w.s, w.K, w.at, w.step, w.first, w.count);
}

/* eig's steps */

/* Balancing's steps. in, big and scale take a float of threadgroup
   memory a thread; iso and rows a float, then an int. */
#define SP_EIG_BAL(T, sfx)                                                    \
  NX_KERNEL(NX_SP_HALF) void sp_eig_in_##sfx(SP_ARGS(sp_eig_words)) {        \
    sp::eig_in<T>(SP_GRP, SP_UNITS, (threadgroup float *)lds,                 \
                  (device const T *)w.a, w.ws, int(w.n), ulong(w.per),        \
                  w.first, w.count);                                          \
  }                                                                           \
  NX_KERNEL(NX_SP_HALF) void sp_eig_count_##sfx(SP_ARGS(sp_eig_words)) {     \
    sp::eig_count<T>(SP_GRP, SP_UNITS, w.ws, int(w.n), ulong(w.per),          \
                     w.first, w.count);                                       \
  }                                                                           \
  NX_KERNEL(NX_SP_HALF) void sp_eig_colcnt_##sfx(SP_ARGS(sp_eig_words)) {    \
    sp::eig_colcnt<T>(SP_GRP, SP_UNITS, w.ws, int(w.n), ulong(w.per),         \
                      w.first, w.count);                                      \
  }                                                                           \
  NX_KERNEL(NX_SP_HALF) void sp_eig_iso_##sfx(SP_ARGS(sp_eig_words)) {       \
    sp::eig_iso<T>(SP_GRP, SP_UNITS, (threadgroup float *)lds, w.ws,          \
                   int(w.n), ulong(w.per), int(w.from), int(w.q), w.first,    \
                   w.count);                                                  \
  }                                                                           \
  NX_KERNEL(NX_SP_HALF) void sp_eig_perm_##sfx(SP_ARGS(sp_eig_words)) {      \
    sp::eig_perm<T>(SP_GRP, SP_UNITS, w.ws, int(w.n), ulong(w.per), w.first,  \
                    w.count);                                                 \
  }                                                                           \
  NX_KERNEL(NX_SP_HALF) void sp_eig_rows_##sfx(SP_ARGS(sp_eig_words)) {      \
    sp::eig_rows<T>(SP_GRP, SP_UNITS, (threadgroup float *)lds,               \
                    (threadgroup int *)(lds + 4 * NX_SP_HALF),                \
                    (device const T *)w.a, w.ws, int(w.n), ulong(w.per),      \
                    int(w.passes), int(w.q), w.first, w.count);               \
  }                                                                           \
  NX_KERNEL(NX_SP_HALF) void sp_eig_big_##sfx(SP_ARGS(sp_eig_words)) {       \
    sp::eig_big<T>(SP_GRP, SP_UNITS, (threadgroup float *)lds, w.ws,          \
                   int(w.n), ulong(w.per), w.first, w.count);                 \
  }                                                                           \
  NX_KERNEL(NX_SP_HALF) void sp_eig_scale_##sfx(SP_ARGS(sp_eig_words)) {     \
    sp::eig_scale<T>(SP_GRP, SP_UNITS, (threadgroup float *)lds, w.ws, w.v,   \
                     int(w.n), ulong(w.per), w.first, w.count);               \
  }

SP_EIG_BAL(float, f32)
SP_EIG_BAL(sp::cf, c64)

#undef SP_EIG_BAL

NX_KERNEL(NX_SP_THREADS) void sp_eig_hd_f32(SP_ARGS(sp_eig_words)) {
  sp::eig_hd<float>(SP_GRP, SP_UNITS, lds, w.ws, int(w.n), int(w.from),
                    int(w.to - w.from), int(w.step), ulong(w.per), w.first,
                    w.count);
}

NX_KERNEL(NX_SP_THREADS) void sp_eig_hd_c64(SP_ARGS(sp_eig_words)) {
  sp::eig_hd<sp::cf>(SP_GRP, SP_UNITS, lds, w.ws, int(w.n), int(w.from),
                     int(w.to - w.from), int(w.step), ulong(w.per), w.first,
                     w.count);
}

NX_KERNEL(NX_SP_HALF) void sp_eig_vcopy_f32(SP_ARGS(sp_eig_words)) {
  sp::eig_vcopy<float>(SP_GRP, SP_UNITS, w.ws, int(w.n), int(w.from),
                       int(w.to - w.from), ulong(w.per), w.first, w.count);
}

NX_KERNEL(NX_SP_HALF) void sp_eig_vcopy_c64(SP_ARGS(sp_eig_words)) {
  sp::eig_vcopy<sp::cf>(SP_GRP, SP_UNITS, w.ws, int(w.n), int(w.from),
                        int(w.to - w.from), ulong(w.per), w.first, w.count);
}

NX_KERNEL(NX_SP_HALF) void sp_eig_clear_f32(SP_ARGS(sp_eig_words)) {
  sp::eig_clears<float>(SP_GRP, SP_UNITS, w.ws, int(w.n), ulong(w.per),
                        w.first, w.count);
}

NX_KERNEL(NX_SP_HALF) void sp_eig_clear_c64(SP_ARGS(sp_eig_words)) {
  sp::eig_clears<sp::cf>(SP_GRP, SP_UNITS, w.ws, int(w.n), ulong(w.per),
                         w.first, w.count);
}

#define SP_EIG_QR(T, sfx)                                                     \
  NX_KERNEL(NX_SP_HALF) void sp_eig_qr_##sfx(SP_ARGS(sp_eig_words)) {        \
    const sp::ms_allowance al = {w.allow, w.win, w.aed, w.pos,                \
                                 w.row,   int(w.q), int(w.epoch)};            \
    sp::eig_qr<T>(SP_GRP, SP_UNITS, (threadgroup float *)lds, w.ws, w.v,      \
                  int(w.n), int(w.itq), int(w.q), al,                         \
                  int(w.ms_sweeps), int(w.ms_shifts), int(w.window),          \
                  ulong(w.per), w.first, w.count);                            \
  }

SP_EIG_QR(float, f32)
SP_EIG_QR(sp::cf, c64)

#undef SP_EIG_QR

NX_KERNEL(NX_SP_HALF) void sp_eig_drain_f32(SP_ARGS(sp_eig_words)) {
  sp::eig_drain<float>(SP_GRP, SP_UNITS, w.ws, w.v, int(w.n), ulong(w.per),
                       w.first, w.count);
}

NX_KERNEL(NX_SP_HALF) void sp_eig_drain_c64(SP_ARGS(sp_eig_words)) {
  sp::eig_drain<sp::cf>(SP_GRP, SP_UNITS, w.ws, w.v, int(w.n), ulong(w.per),
                        w.first, w.count);
}

NX_KERNEL(NX_SP_HALF) void sp_eig_w_f32(SP_ARGS(sp_eig_words)) {
  sp::eig_w<float>(SP_GRP, SP_UNITS, w.w, w.ends, w.ws, int(w.n),
                   ulong(w.per), w.first, w.count);
}

NX_KERNEL(NX_SP_HALF) void sp_eig_w_c64(SP_ARGS(sp_eig_words)) {
  sp::eig_w<sp::cf>(SP_GRP, SP_UNITS, w.w, w.ends, w.ws, int(w.n),
                    ulong(w.per), w.first, w.count);
}

NX_KERNEL(NX_SP_HALF) void sp_eig_norms_f32(SP_ARGS(sp_eig_words)) {
  sp::eig_norms<float>(SP_GRP, SP_UNITS, w.ws, int(w.n), ulong(w.per),
                       w.first, w.count);
}

NX_KERNEL(NX_SP_HALF) void sp_eig_norms_c64(SP_ARGS(sp_eig_words)) {
  sp::eig_norms<sp::cf>(SP_GRP, SP_UNITS, w.ws, int(w.n), ulong(w.per),
                        w.first, w.count);
}

NX_KERNEL(NX_SP_HALF) void sp_eig_xinit_f32(SP_ARGS(sp_eig_words)) {
  sp::eig_xinit<float>(SP_GRP, SP_UNITS, w.ws, int(w.n), int(w.col),
                       ulong(w.per), w.first, w.count);
}

NX_KERNEL(NX_SP_HALF) void sp_eig_xinit_c64(SP_ARGS(sp_eig_words)) {
  sp::eig_xinit<sp::cf>(SP_GRP, SP_UNITS, w.ws, int(w.n), int(w.col),
                        ulong(w.per), w.first, w.count);
}

NX_KERNEL(NX_SP_HALF) void sp_eig_block_f32(SP_ARGS(sp_eig_words)) {
  sp::eig_block<float>(SP_GRP, SP_UNITS, (threadgroup float *)lds, w.ws,
                       int(w.n), ulong(w.per), int(w.col), int(w.step),
                       int(w.from), int(w.q), w.first, w.count);
}

NX_KERNEL(NX_SP_HALF) void sp_eig_block_c64(SP_ARGS(sp_eig_words)) {
  sp::eig_block<sp::cf>(SP_GRP, SP_UNITS, (threadgroup float *)lds, w.ws,
                        int(w.n), ulong(w.per), int(w.col), int(w.step),
                        int(w.from), int(w.q), w.first, w.count);
}

NX_KERNEL(NX_SP_HALF) void sp_eig_zcopy_f32(SP_ARGS(sp_eig_words)) {
  sp::eig_zcopy<float>(SP_GRP, SP_UNITS, w.ws, w.v, int(w.n), int(w.col),
                       ulong(w.per), w.first, w.count);
}

NX_KERNEL(NX_SP_HALF) void sp_eig_zcopy_c64(SP_ARGS(sp_eig_words)) {
  sp::eig_zcopy<sp::cf>(SP_GRP, SP_UNITS, w.ws, w.v, int(w.n), int(w.col),
                        ulong(w.per), w.first, w.count);
}

NX_KERNEL(NX_SP_HALF) void sp_eig_zx_f32(SP_ARGS(sp_eig_words)) {
  sp::eig_zx<float>(SP_GRP, SP_UNITS, w.ws, w.v, int(w.n), ulong(w.per),
                    w.first, w.count);
}

NX_KERNEL(NX_SP_HALF) void sp_eig_zx_c64(SP_ARGS(sp_eig_words)) {
  sp::eig_zx<sp::cf>(SP_GRP, SP_UNITS, w.ws, w.v, int(w.n), ulong(w.per),
                     w.first, w.count);
}

NX_KERNEL(NX_SP_HALF) void sp_eig_finish(SP_ARGS(sp_eig_words)) {
  sp::eig_finish(SP_GRP, SP_UNITS, (threadgroup float *)lds,
                 (threadgroup int *)(lds + 4 * NX_SP_HALF), w.v, w.ws,
                 int(w.n), w.parts == 2, ulong(w.per), w.first, w.count);
}
