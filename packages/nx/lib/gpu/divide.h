/*---------------------------------------------------------------------------
   Copyright (c) 2026 The Raven authors. All rights reserved.
   SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*/

/* Division by an invariant integer, as nx.cuda and nx.amd divide indices
   below 2^32 (Granlund and Montgomery, 1994). d's word [w] (Divide.word)
   holds s = ceil(log2 d) in its high half and
   m = floor(2^32 (2^s - d) / d) + 1, below 2^32, in its low one, and
   n / d is (floor(n m / 2^32) + n) >> s for every n below 2^32:
   (2^32 + m) d exceeds 2^(32 + s) by some e, 0 < e <= d <= 2^s, so the
   product exceeds n / d by n e / (d 2^(32 + s)) < 1 / d, short of the next
   integer. A product's high half, an add and a shift, where a GPU divides
   in software. A macro, so that host code and each device's read it. */

#ifndef NX_GPU_DIVIDE_H
#define NX_GPU_DIVIDE_H

#include <stdint.h>

/* [n] / d, a uint64_t, for an unsigned 32-bit [n], by d's word [w]. */
#define NX_DIVIDE(n, w)                                                        \
  (((((uint64_t)(uint32_t)(n) * (uint32_t)(w)) >> 32) + (uint32_t)(n)) >>      \
   ((uint64_t)(w) >> 32))

#endif
