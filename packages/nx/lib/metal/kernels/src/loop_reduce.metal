/*---------------------------------------------------------------------------
   Copyright (c) 2026 The Raven authors. All rights reserved.
   SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*/

/* A reduction's interpreters and its direct and centered kernels
   (loop.h), in a metallib of their own, each pipeline made for its key:
   the classes of kinds its tape holds (tape.h, Keys), or a direct
   reduction's compute type and terms' width. */

#define NX_TAPE_CALLS
#include "loop.h"

LOOP_KERNELS(loop_reduce, reduced)

/* A direct reduction holds no planes and no constants: its scratch alone.
   A Logsumexp's or Moments' second pass, with its first where it runs in
   one launch, takes a kernel of its own. */
LOOP_KERNEL(loop_reduce_direct) {
  if (key_columns) return column_mode(loop_of(w, pl, me, 4, false), gid);
  reduce_mode<by_registers, 4>(loop_of(w, pl, me, 4, false), pl, gid);
}

LOOP_KERNEL(loop_reduce_centered) {
  reduce_mode<by_centered, 4>(loop_of(w, pl, me, 4, false), pl, gid);
}
