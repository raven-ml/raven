/*---------------------------------------------------------------------------
   Copyright (c) 2026 The Raven authors. All rights reserved.
   SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*/

#include <caml/mlvalues.h>

#include "nx_array.h"
#include "rig.h"

/* The door alone: three operands read and released, with no kernel. */

value nx_array_bench_read_3(value z, value x, value y) {
  int dt = nx_array_dtype(z);
  nx_operand in[3] = {{z, dt, 1}, {x, dt, 0}, {y, dt, 0}};
  nx_array a[3];
  int e = nx_read(3, in, a);
  if (!e) nx_done(3, a);
  return Val_int(e);
}

/* The door and the coalescer: three operands read, one loop formed, the
   operands released. */

value nx_array_bench_loop_3(value z, value x, value y) {
  int dt = nx_array_dtype(z);
  nx_operand in[3] = {{z, dt, 1}, {x, dt, 0}, {y, dt, 0}};
  nx_array a[3];
  nx_loop l;
  int e = nx_read(3, in, a);
  if (e) return Val_int(e);
  e = nx_coalesce(3, a, &l);
  nx_done(3, a);
  return Val_int(e ? e : l.rank);
}

/* Whether a claim answer holds the claim. */
static int held(enum rig_claim c) {
  return c == RIG_CLAIMED || c == RIG_WAIT || c == RIG_LOST;
}

/* The door's floor: the claims nx_read takes on three buffers, for writing
   the first, and their release. */

value nx_array_bench_claim_3(value z, value x, value y) {
  enum rig_claim cz = rig_buffer_claim(z, RIG_READ_WRITE);
  enum rig_claim cx = rig_buffer_claim(x, RIG_READ);
  enum rig_claim cy = rig_buffer_claim(y, RIG_READ);
  if (held(cz)) rig_buffer_release(z);
  if (held(cx)) rig_buffer_release(x);
  if (held(cy)) rig_buffer_release(y);
  return Val_unit;
}
