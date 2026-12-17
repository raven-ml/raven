/*---------------------------------------------------------------------------
   Copyright (c) 2026 The Raven authors. All rights reserved.
   SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*/

/* What the pool's probe stubs share: rig's clock, signed, and how long a
   probe waits for the pool before it gives up. */

#ifndef RIG_POOL_PROBE_H
#define RIG_POOL_PROBE_H

#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>

#include "rig_clock.h"

/* The nanoseconds a probe body waits for another call, which rig_pool.h
   forbids, before it gives up: half the test's limit, WINDTRAP_TIMEOUT
   seconds, read once, so that a pool that breaks a promise fails the test
   with the probe's answer, before the limit ends it. Far longer than any
   wakeup: only a pool that never runs the awaited chunk, or never ends the
   awaited job, reaches it. */
static inline int64_t patience(void) {
  /* windtrap's limit where WINDTRAP_TIMEOUT is unset, in seconds. */
  const double default_limit_s = 600.;
  static _Atomic int64_t cached;
  int64_t ns = atomic_load_explicit(&cached, memory_order_relaxed);
  if (ns == 0) {
    const char *limit = getenv("WINDTRAP_TIMEOUT");
    double s = limit == NULL ? 0. : strtod(limit, NULL);
    ns = (int64_t)((s > 0. ? s : default_limit_s) * 0.5e9);
    atomic_store_explicit(&cached, ns, memory_order_relaxed);
  }
  return ns;
}

static inline int64_t now_ns(void) { return (int64_t)rig_now_ns(); }

#endif
