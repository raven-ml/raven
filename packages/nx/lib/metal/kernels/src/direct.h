/*---------------------------------------------------------------------------
   Copyright (c) 2026 The Raven authors. All rights reserved.
   SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*/

/* What the direct maps (direct.metal) and the direct scans
   (scan_steps.metal) share: how an operand's held words come to the op,
   and the long kinds' split. */

#ifndef NX_METAL_DIRECT_H
#define NX_METAL_DIRECT_H

#include "tape.h"

#define EACH4 _Pragma("unroll") for (uint v = 0; v < 4; v++)
#define ROLLED4                                                                \
  _Pragma("clang loop unroll(disable)") for (uint v = 0; v < 4; v++)

/* An operand's held words [y] as the op takes them, by [how]. */
__attribute__((always_inline)) static inline void
direct_in(uint how, thread uint *y) {
  switch (how) {
  case NX_DIRECT_TRUTH: EACH4 y[v] = y[v] != 0 ? 1u : 0u; return;
  case NX_DIRECT_BF16:
    EACH4 y[v] = as_type<uint>(nx_bf16_to_float(ushort(y[v])));
    return;
  case NX_DIRECT_F16:
    EACH4 y[v] = as_type<uint>(nx_metal_f16_to_float(ushort(y[v])));
    return;
  }
}

/* How form [f]'s operand [j] comes to the op. */
__attribute__((always_inline)) static inline uint
direct_how(u64 f, uint j) {
  return uint(f >> (NX_DIRECT_OPERANDS + 4 * j + 2)) & 3;
}

/* REAL1S in two, as measured on an M1 Max: a kind runs unrolled where
   that gains on its own map and costs no other kind's. Rolling all of
   REAL1S takes exp over 1M elements from 2.21 ms to 2.40. Unrolled, expm1
   and log1p over 1M take 2.75 and 3.25 ms against 2.59 and 3.06 rolled,
   and t_add 8192^2 30.6 ms against 29.9; fdiv takes 2.43 ms against 1.95,
   so REAL2S stays rolled. Each of REAL1S_SHORT rolled alone takes longer
   over 1M, and no other kind's map gains: recip 2.34 ms against 2.11,
   sqrt 2.37 against 2.19, exp2 2.39 against 2.27, log 2.56 against 2.45,
   log2 2.73 against 2.57. The narrow fmas run unrolled: rolled, a
   bfloat16 fma over 2M elements takes 5.17 ms against 3.54, and t_add
   34.3 ms. */
#define REAL1S_SHORT(X, S, T)                                                  \
  X(S, T, RECIP, recip) X(S, T, SQRT, sqrt) X(S, T, EXP, exp)                  \
  X(S, T, EXP2, exp2) X(S, T, LOG, log) X(S, T, LOG2, log2)
#define REAL1S_LONG(X, S, T)                                                   \
  X(S, T, LOG1P, log1p) X(S, T, EXPM1, expm1) X(S, T, SIN, sin)                \
  X(S, T, COS, cos) X(S, T, TAN, tan) X(S, T, ASIN, asin)                      \
  X(S, T, ACOS, acos) X(S, T, ATAN, atan) X(S, T, SINH, sinh)                  \
  X(S, T, COSH, cosh) X(S, T, TANH, tanh) X(S, T, ERF, erf)

#endif
