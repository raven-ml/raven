/*---------------------------------------------------------------------------
   Copyright (c) 2026 The Raven authors. All rights reserved.
   SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*/

/* For rig's tests: Rig_remote_proxy.Probe, which holds a link's transfers
   and counts its release entrants through the hook the link calls at each
   point of its protocol. */

#define _GNU_SOURCE

#include <caml/alloc.h>
#include <caml/memory.h>
#include <caml/mlvalues.h>
#include <caml/threads.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>

#include "rig_clock.h"
#include "rig_edge.h"
#include "rig_remote_proxy_stubs.h"

/* rig_now_ns, signed for the arithmetic of deadlines. */
static int64_t now_ns(void) { return (int64_t)rig_now_ns(); }

static pthread_mutex_t hook_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t hook_cv;
static pthread_once_t hook_once = PTHREAD_ONCE_INIT;

/* Every stub inits [hook_cv] first, as the link inits its conditions. */
static void hook_init(void) { rig_cond_init(&hook_cv); }

static int armed, held, entered, waiters;

/* The longest an observation waits in C, in nanoseconds. It then returns to
   OCaml, where a signal's handler can run, and OCaml calls it again. */
static const int64_t slice = 200000000LL;

/* Holds the thread that reaches the armed point until resume, which a test
   that arms the probe calls as it ends, failed or not. */
static void hook(enum rig_remote_link_point at, int waiting) {
  pthread_mutex_lock(&hook_mu);
  if (armed == (int)at + 1) {
    held = 1;
    pthread_cond_broadcast(&hook_cv);
    while (armed) pthread_cond_wait(&hook_cv, &hook_mu);
  } else if (armed && at == RIG_REMOTE_LINK_RELEASING) {
    entered++;
    waiters += waiting;
    pthread_cond_broadcast(&hook_cv);
  }
  pthread_mutex_unlock(&hook_mu);
}

value caml_rig_remote_probe_arm(value point) {
  CAMLparam1(point);
  pthread_once(&hook_once, hook_init);
  pthread_mutex_lock(&hook_mu);
  armed = Int_val(point) + 1;
  held = entered = waiters = 0;
  pthread_mutex_unlock(&hook_mu);
  atomic_store_explicit(&rig_remote_link_hook, hook, memory_order_release);
  CAMLreturn(Val_unit);
}

/* Whether a thread is held, once one is or a slice has passed. */
value caml_rig_remote_probe_held(value unit) {
  CAMLparam1(unit);
  pthread_once(&hook_once, hook_init);
  caml_release_runtime_system();
  pthread_mutex_lock(&hook_mu);
  int64_t until = now_ns() + slice;
  while (!held && now_ns() < until)
    rig_cond_wait_until(&hook_cv, &hook_mu, (uint64_t)until);
  int observed = held;
  pthread_mutex_unlock(&hook_mu);
  caml_acquire_runtime_system();
  CAMLreturn(Val_bool(observed));
}

/* The release entrants and those waiting, once [n] entered or a slice has
   passed. */
value caml_rig_remote_probe_releases(value n) {
  CAMLparam1(n);
  CAMLlocal1(result);
  int want = Int_val(n);
  pthread_once(&hook_once, hook_init);
  caml_release_runtime_system();
  pthread_mutex_lock(&hook_mu);
  int64_t until = now_ns() + slice;
  while (entered < want && now_ns() < until)
    rig_cond_wait_until(&hook_cv, &hook_mu, (uint64_t)until);
  int e = entered, w = waiters;
  pthread_mutex_unlock(&hook_mu);
  caml_acquire_runtime_system();
  result = caml_alloc_tuple(2);
  Store_field(result, 0, Val_int(e));
  Store_field(result, 1, Val_int(w));
  CAMLreturn(result);
}

value caml_rig_remote_probe_resume(value unit) {
  CAMLparam1(unit);
  pthread_once(&hook_once, hook_init);
  pthread_mutex_lock(&hook_mu);
  armed = 0;
  pthread_cond_broadcast(&hook_cv);
  pthread_mutex_unlock(&hook_mu);
  CAMLreturn(Val_unit);
}

