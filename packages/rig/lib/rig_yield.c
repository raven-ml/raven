/*---------------------------------------------------------------------------
   Copyright (c) 2026 The Raven authors. All rights reserved.
   SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*/

/* rig_yield, which gives the processor to another thread. */

/* -std=c11 hides POSIX's names in glibc's headers: _DEFAULT_SOURCE asks
   for them. */
#define _DEFAULT_SOURCE

#include <unistd.h>

#if defined(_WIN32)
#include <windows.h>
#elif defined(_POSIX_THREADS) && _POSIX_THREADS >= 0
#include <sched.h>
#endif

#include "rig_stubs.h"

/* POSIX 2001 gives sched_yield with its threads option, and POSIX 2008 to
   every system. A system without threads has no other thread to give the
   processor to. */
void rig_yield(void) {
#if defined(_WIN32)
  SwitchToThread();
#elif defined(_POSIX_THREADS) && _POSIX_THREADS >= 0
  sched_yield();
#endif
}
