/*---------------------------------------------------------------------------
   Copyright (c) 2026 The Raven authors. All rights reserved.
   SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*/

/* A map's interpreters (loop.h), in a metallib of their own, each
   pipeline made for its key: the classes of kinds its tape holds
   (tape.h, Keys). */

#define NX_TAPE_CALLS
#include "loop.h"

LOOP_KERNELS(loop_map, mapped)

/* A map's kernels of tiles and of padded loads, at 4 elements a thread:
   their paths cost no other map. */
LOOP_KERNEL(loop_map_tiled) {
  loop c = loop_of(w, pl, me, 4, false);
  c.tiled = true;
  mapped<4>(c, pl, gid);
}

LOOP_KERNEL(loop_map_padded) {
  loop c = loop_of(w, pl, me, 4, false);
  c.pads = true;
  mapped<4>(c, pl, gid);
}
