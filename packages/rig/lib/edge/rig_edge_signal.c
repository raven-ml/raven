/*---------------------------------------------------------------------------
   Copyright (c) 2026 The Raven authors. All rights reserved.
   SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*/

/* A thread's signal mask: rig_mask, rig_unmask, rig_shield, rig_unshield,
   rig_unblock and rig_block. */

/* -std=c11 hides POSIX's names in glibc's headers: _DEFAULT_SOURCE asks
   for them. */
#define _DEFAULT_SOURCE

#include <stddef.h>
#include <unistd.h>

#include "rig_edge.h"

/* Windows has no signal masks, though winpthreads defines
   _POSIX_THREADS. */
#if !defined(_WIN32) && defined(_POSIX_THREADS) && _POSIX_THREADS >= 0

#include <pthread.h>
#include <signal.h>

#define CAML_NAME_SPACE
#include <caml/misc.h>

/* The thread's state: [masks], the rig_mask () calls it has not yet ended,
   and [outer], its mask before the first of them; [shields], the
   rig_shield () calls among them; [window], the depth of the calls at
   which a wait has given [outer] back, or 0. */
static _Thread_local int masks, shields, window;
static _Thread_local sigset_t outer;

/* Sets the thread's mask, or stops the process: a thread that runs on
   unmasked would take a signal's exception where none may land. */
static void set_mask(int how, const sigset_t *set, sigset_t *old) {
  int e = pthread_sigmask(how, set, old);
  if (e != 0) caml_fatal_error("rig: pthread_sigmask failed with error %d", e);
}

/* Blocks every signal but those a fault raises, which a thread that blocks
   them cannot take. */
static void block_all(sigset_t *old) {
  static const int faults[] = {SIGSEGV, SIGBUS,  SIGFPE, SIGILL,
                               SIGTRAP, SIGABRT, SIGSYS};
  sigset_t all;
  sigfillset(&all);
  for (size_t i = 0; i < sizeof faults / sizeof *faults; i++)
    sigdelset(&all, faults[i]);
  set_mask(SIG_BLOCK, &all, old);
}

/* Gives the thread back [outer]. A signal still pending in the kernel is
   delivered before pthread_sigmask returns, and the runtime's record of it
   makes the next poll point run its handler. */
static void give_back(void) { set_mask(SIG_SETMASK, &outer, NULL); }

/* A call that starts inside a wait's window, from a handler or a callback
   that runs there, blocks again, and its end opens the window again. A wait
   of its own closes the outer window for the rest of the outer wait, which
   stays blocked: a signal then waits for the outer wait's end. */
void rig_mask(void) {
  if (masks++ == 0) block_all(&outer);
  else if (window > 0) block_all(NULL);
}

int rig_unmask(void) {
  if (--masks == 0) {
    window = 0;
    give_back();
    return 1;
  }
  if (window == masks) give_back();
  return 0;
}

void rig_shield(void) {
  rig_mask();
  shields++;
}

int rig_unshield(void) {
  shields--;
  return rig_unmask();
}

void rig_unblock(void) {
  if (masks == 0 || shields > 0) return;
  window = masks;
  give_back();
}

void rig_block(void) {
  if (masks == 0 || window != masks) return;
  window = 0;
  block_all(NULL);
}

#else

void rig_mask(void) {}
int rig_unmask(void) { return 0; }
void rig_shield(void) {}
int rig_unshield(void) { return 0; }
void rig_unblock(void) {}
void rig_block(void) {}

#endif
