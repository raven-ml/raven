/*---------------------------------------------------------------------------
   Copyright (c) 2026 The Raven authors. All rights reserved.
   SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*/

/* rig's time base, from C. rig_clock.mli states what it is for, which clock of
   the system it is, what it counts, and what a driver must do. */

#ifndef RIG_CLOCK_H
#define RIG_CLOCK_H

#include <stdint.h>

/* On Windows each library's stubs are a DLL, which flexdll links when a
   bytecode program or a toplevel loads it. A direct call reaches 2 GiB, and
   another DLL may lie farther. Outside rig.clock this function is dllimport,
   so each call goes through a pointer, which reaches any address. rig.clock's
   dune defines RIG_CLOCK_EXTERN as extern for its own C. */
#ifndef RIG_CLOCK_EXTERN
#ifdef _WIN32
#define RIG_CLOCK_EXTERN __declspec(dllimport) extern
#else
#define RIG_CLOCK_EXTERN extern
#endif
#endif

/* The time, in nanoseconds: Rig_clock.now. It may be called without the
   OCaml runtime. */
RIG_CLOCK_EXTERN uint64_t rig_now_ns(void);

#endif
