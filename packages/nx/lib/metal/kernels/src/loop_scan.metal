/*---------------------------------------------------------------------------
   Copyright (c) 2026 The Raven authors. All rights reserved.
   SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*/

/* A scan's interpreters (loop.h), in a metallib of their own, each
   pipeline made for its key: the classes of kinds its tape holds (tape.h,
   Keys) and its chain's compute type. */

#define NX_TAPE_CALLS
#include "loop.h"

LOOP_KERNELS(loop_scan, scanned)
