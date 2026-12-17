/*---------------------------------------------------------------------------
   Copyright (c) 2026 The Raven authors. All rights reserved.
   SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*/

/* rig's time base, rig_now_ns. */

/* -std=c11 hides POSIX's names in glibc's headers: _DEFAULT_SOURCE asks
   for them. */
#define _DEFAULT_SOURCE

#include <stdint.h>
#include <unistd.h>

#define CAML_NAME_SPACE
#include <caml/misc.h>
#include <caml/mlvalues.h>

#include "rig_clock.h"

#define NS_PER_S UINT64_C(1000000000)

#if defined(_WIN32)

#include <windows.h>

/* A stub DLL loaded at run time reaches no clock_gettime, which is
   winpthreads' (packages/rig/dune). */
uint64_t rig_now_ns(void) {
  LARGE_INTEGER count, frequency;
  QueryPerformanceCounter(&count);
  QueryPerformanceFrequency(&frequency);
  uint64_t c = (uint64_t)count.QuadPart, f = (uint64_t)frequency.QuadPart;
  return c / f * NS_PER_S + c % f * NS_PER_S / f;
}

#elif defined(__APPLE__)

#include <time.h>

uint64_t rig_now_ns(void) { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }

#elif defined(_POSIX_MONOTONIC_CLOCK) && _POSIX_MONOTONIC_CLOCK >= 0

#include <time.h>

/* A C library that defines the option as 0, as glibc does, has the clock
   only where the kernel does. */
uint64_t rig_now_ns(void) {
  struct timespec t;
  if (clock_gettime(CLOCK_MONOTONIC, &t) != 0)
    caml_fatal_error("rig: the system has no monotonic clock");
  return (uint64_t)t.tv_sec * NS_PER_S + (uint64_t)t.tv_nsec;
}

#else

#include <sys/time.h>

uint64_t rig_now_ns(void) {
  struct timeval t;
  gettimeofday(&t, NULL);
  return (uint64_t)t.tv_sec * NS_PER_S + (uint64_t)t.tv_usec * 1000;
}

#endif

/* Rig_clock.now */

intnat caml_rig_clock_now(value unit) {
  (void)unit;
  return (intnat)rig_now_ns();
}

value caml_rig_clock_now_byte(value unit) {
  return Val_long(caml_rig_clock_now(unit));
}
