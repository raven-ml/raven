/*---------------------------------------------------------------------------
   Copyright (c) 2026 The Raven authors. All rights reserved.
   SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*/

/* The devices' handlers of a fork (rig_device.c), registered as rig
   starts: before any thread can hold a lock, and outside any other
   thread's pthread_once, which a child forked inside it on macOS never
   leaves. A toplevel that loads rig's modules twice calls this twice, and
   the second registers nothing: handlers registered twice would take the
   devices' mutexes twice before a fork. */

/* -std=c11 hides POSIX's names in glibc's headers: _DEFAULT_SOURCE asks
   for them. */
#define _DEFAULT_SOURCE

#include <stdatomic.h>
#include <unistd.h>

#define CAML_NAME_SPACE
#include <caml/misc.h>
#include <caml/mlvalues.h>

#include "rig_stubs.h"

static atomic_int watching;

value caml_rig_watch_forks(value v_unit) {
  (void)v_unit;
  if (atomic_exchange(&watching, 1)) return Val_unit;
  /* Windows has no fork, though winpthreads defines _POSIX_THREADS; a
     system without threads has no pthread_atfork. */
#if !defined(_WIN32) && defined(_POSIX_THREADS) && _POSIX_THREADS >= 0
  int e = pthread_atfork(rig_forking, rig_forked_parent, rig_forked_child);
  if (e != 0) caml_fatal_error("rig: pthread_atfork failed with error %d", e);
#endif
  return Val_unit;
}
