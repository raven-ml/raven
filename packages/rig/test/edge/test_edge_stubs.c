/*---------------------------------------------------------------------------
   Copyright (c) 2026 The Raven authors. All rights reserved.
   SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*/

/* rig_edge.h's timed wait, driven as its callers drive it: a loop on a
   flag and a deadline. */

#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>

#define CAML_NAME_SPACE
#include <caml/alloc.h>
#include <caml/fail.h>
#include <caml/memory.h>
#include <caml/mlvalues.h>
#include <caml/threads.h>

#include "rig_clock.h"
#include "rig_edge.h"

struct waiter {
  pthread_mutex_t mu;
  pthread_cond_t cv;
  int waiting, flag;
};

/* Waits on [w] for its flag until [until], as rig's callers do: whether
   the flag was set. */
static int await(struct waiter *w, uint64_t until) {
  pthread_mutex_lock(&w->mu);
  w->waiting = 1;
  while (!w->flag)
    if (rig_cond_wait_until(&w->cv, &w->mu, until)) break;
  int flag = w->flag;
  pthread_mutex_unlock(&w->mu);
  return flag;
}

/* Sets [w]'s flag and broadcasts once its waiter waits: the waiter holds
   the mutex from its [waiting] until its wait releases it. */
static void *broadcast(void *p) {
  struct waiter *w = p;
  for (;;) {
    pthread_mutex_lock(&w->mu);
    if (w->waiting) {
      w->flag = 1;
      pthread_cond_broadcast(&w->cv);
      pthread_mutex_unlock(&w->mu);
      return NULL;
    }
    pthread_mutex_unlock(&w->mu);
  }
}

/* A wait until [v_ns] nanoseconds from now, by a thread that holds the
   runtime released, with a broadcaster if [v_broadcast]: (whether the
   flag was set, rig_now_ns () as the wait ended minus its deadline). */
value edge_test_wait(value v_ns, value v_broadcast) {
  CAMLparam2(v_ns, v_broadcast);
  CAMLlocal1(r);
  struct waiter w = {.waiting = 0, .flag = 0};
  pthread_mutex_init(&w.mu, NULL);
  rig_cond_init(&w.cv);
  pthread_t t;
  int threaded = Bool_val(v_broadcast);
  if (threaded && pthread_create(&t, NULL, broadcast, &w) != 0)
    caml_failwith("pthread_create");
  caml_release_runtime_system();
  uint64_t until = rig_now_ns() + (uint64_t)Long_val(v_ns);
  int flag = await(&w, until);
  int64_t late = (int64_t)(rig_now_ns() - until);
  if (threaded) pthread_join(t, NULL);
  caml_acquire_runtime_system();
  pthread_cond_destroy(&w.cv);
  pthread_mutex_destroy(&w.mu);
  r = caml_alloc_tuple(2);
  Store_field(r, 0, Val_bool(flag));
  Store_field(r, 1, Val_long((intnat)late));
  CAMLreturn(r);
}
