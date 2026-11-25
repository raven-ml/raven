/*---------------------------------------------------------------------------
   Copyright (c) 2026 The Raven authors. All rights reserved.
   SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*/

/* The loops' kernels that run no tape, in the library: a row's direct
   reductions, the merge of an output's groups and a scan's carries
   (loop.h). */

#include "loop.h"

/* A row's kernels (kernels.h, NX_METAL_ROW_KERNELS). */
#define ROW_KERNEL(X, name, rk, dt, how, E)                                    \
  LOOP_KERNEL(name) {                                                          \
    reduce_mode<by_row<rk, dt, how, E>, 4>(loop_of(w, pl, me, 4, false), pl,   \
                                           gid);                               \
  }
NX_METAL_ROW_KERNELS(ROW_KERNEL, 0)

LOOP_KERNEL(loop_merge) {
  merge_mode(loop_of(w, pl, me, 1, wide_of(w)), gid);
}

LOOP_KERNEL(loop_carries) {
  const loop c = loop_of(w, pl, me, 1, wide_of(w));
  const int rk = int(hd(c, NX_LOOP_REDUCTION) & 0xff);
  if (rk == NX_LOOP_LOGSUMEXP || rk == NX_LOOP_MOMENTS) net_chain(c, gid);
  else carries_mode(c, gid);
}
