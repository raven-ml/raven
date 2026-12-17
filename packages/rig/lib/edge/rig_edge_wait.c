/*---------------------------------------------------------------------------
   Copyright (c) 2026 The Raven authors. All rights reserved.
   SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*/

/* Conditions and mutexes: timed waits on a condition, rig_cond_init and
   rig_cond_wait_until, by rig_now_ns, so that a step of the wall clock
   neither lengthens nor cuts a wait where the system allows; the wake of
   its waiters, rig_cond_broadcast; and rig_mutex_try. */

/* -std=c11 hides POSIX's names in glibc's headers: _DEFAULT_SOURCE asks
   for them. */
#define _DEFAULT_SOURCE

#include <errno.h>
#include <pthread.h>
#include <stdint.h>
#include <unistd.h>

#define CAML_NAME_SPACE
#include <caml/misc.h>

#include "rig_clock.h"
#include "rig_edge.h"

#define NS_PER_S UINT64_C(1000000000)

/* Stops the process if [call] answered the error [e]: a condition that is
   not one, or a wait that did not wait, would break every caller. */
static void check(int e, const char *call) {
  if (e != 0) caml_fatal_error("rig: %s failed with error %d", call, e);
}

#if defined(_WIN32) || defined(__APPLE__)

#include <time.h>

/* macOS and winpthreads wait for the time left. */

void rig_cond_init(pthread_cond_t *c) {
  check(pthread_cond_init(c, NULL), "pthread_cond_init");
}

int rig_cond_wait_until(pthread_cond_t *c, pthread_mutex_t *m,
                        uint64_t until) {
  uint64_t now = rig_now_ns();
  if (now >= until) return 1;
  uint64_t left = until - now;
  struct timespec t = {(time_t)(left / NS_PER_S), (long)(left % NS_PER_S)};
  int e = pthread_cond_timedwait_relative_np(c, m, &t);
  if (e != ETIMEDOUT) check(e, "pthread_cond_timedwait_relative_np");
  return rig_now_ns() >= until;
}

#elif defined(_POSIX_THREADS) && _POSIX_THREADS >= 0 &&                     \
    defined(_POSIX_CLOCK_SELECTION) && _POSIX_CLOCK_SELECTION >= 0 &&       \
    defined(_POSIX_MONOTONIC_CLOCK) && _POSIX_MONOTONIC_CLOCK >= 0

#include <time.h>

/* The condition waits on CLOCK_MONOTONIC, which rig_now_ns reads on such a
   system: [until] is the wait's deadline as it is. */

void rig_cond_init(pthread_cond_t *c) {
  pthread_condattr_t a;
  check(pthread_condattr_init(&a), "pthread_condattr_init");
  /* A C library that defines the clock's option as 0, as glibc does, has
     the clock only where the kernel does. */
  check(pthread_condattr_setclock(&a, CLOCK_MONOTONIC),
        "pthread_condattr_setclock");
  check(pthread_cond_init(c, &a), "pthread_cond_init");
  check(pthread_condattr_destroy(&a), "pthread_condattr_destroy");
}

int rig_cond_wait_until(pthread_cond_t *c, pthread_mutex_t *m,
                        uint64_t until) {
  struct timespec t = {(time_t)(until / NS_PER_S), (long)(until % NS_PER_S)};
  int e = pthread_cond_timedwait(c, m, &t);
  if (e != ETIMEDOUT) check(e, "pthread_cond_timedwait");
  return rig_now_ns() >= until;
}

#elif defined(_POSIX_THREADS) && _POSIX_THREADS >= 0

#include <sys/time.h>
#include <time.h>

/* Threads, but no condition on the monotonic clock, as the BSDs' headers
   state: the condition waits on the time of day until the time left has
   passed on it. A step of the wall clock lengthens or cuts that wait; the
   caller's loop on rig_now_ns waits again after a cut one. A wait longer
   than MOST_WAIT_NS returns after it, as a spurious wake-up, so that the
   deadline fits a time_t. */

#define MOST_WAIT_NS (3600 * NS_PER_S)

void rig_cond_init(pthread_cond_t *c) {
  check(pthread_cond_init(c, NULL), "pthread_cond_init");
}

int rig_cond_wait_until(pthread_cond_t *c, pthread_mutex_t *m,
                        uint64_t until) {
  uint64_t now = rig_now_ns();
  if (now >= until) return 1;
  uint64_t left = until - now;
  if (left > MOST_WAIT_NS) left = MOST_WAIT_NS;
  struct timeval day;
  gettimeofday(&day, NULL);
  uint64_t ns = (uint64_t)day.tv_usec * 1000 + left % NS_PER_S;
  struct timespec t = {
      day.tv_sec + (time_t)(left / NS_PER_S + ns / NS_PER_S),
      (long)(ns % NS_PER_S)};
  int e = pthread_cond_timedwait(c, m, &t);
  if (e != ETIMEDOUT) check(e, "pthread_cond_timedwait");
  return rig_now_ns() >= until;
}

#else

/* No threads: nothing could signal [c], so the wait gives [m] up for a
   moment and returns, and its caller loops on its own condition and
   deadline. */

void rig_cond_init(pthread_cond_t *c) {
  check(pthread_cond_init(c, NULL), "pthread_cond_init");
}

int rig_cond_wait_until(pthread_cond_t *c, pthread_mutex_t *m,
                        uint64_t until) {
  (void)c;
  check(pthread_mutex_unlock(m), "pthread_mutex_unlock");
  check(pthread_mutex_lock(m), "pthread_mutex_lock");
  return rig_now_ns() >= until;
}

#endif

/* Wakes and tries */

#if defined(_WIN32) || (defined(_POSIX_THREADS) && _POSIX_THREADS >= 0)

void rig_cond_broadcast(pthread_cond_t *c) {
  check(pthread_cond_broadcast(c), "pthread_cond_broadcast");
}

int rig_mutex_try(pthread_mutex_t *m) {
  int e = pthread_mutex_trylock(m);
  if (e == EBUSY) return 0;
  check(e, "pthread_mutex_trylock");
  return 1;
}

#else

/* No threads: nothing waits on [c], and no other thread holds [m]. */

void rig_cond_broadcast(pthread_cond_t *c) { (void)c; }

int rig_mutex_try(pthread_mutex_t *m) {
  check(pthread_mutex_lock(m), "pthread_mutex_lock");
  return 1;
}

#endif
