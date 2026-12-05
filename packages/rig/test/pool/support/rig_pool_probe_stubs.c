/*---------------------------------------------------------------------------
   Copyright (c) 2026 The Raven authors. All rights reserved.
   SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*/

/* Probes of rig_pool.h for the pool's suite: jobs whose bodies record what the
   pool did with them, called from OCaml as a consumer's stubs call the pool.
   They build on every system the pool does.

   Some bodies wait for another call, up to [patience] (rig_pool_probe.h), to
   force a chunk onto a worker or to hold a job open. */

#define _GNU_SOURCE

#include <caml/alloc.h>
#include <caml/fail.h>
#include <caml/memory.h>
#include <caml/mlvalues.h>
#include <caml/signals.h>

#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>

#if defined(_WIN32)
#include <windows.h>
#else
#include <sched.h>
#endif

#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif

#include "rig_pool.h"
#include "rig_pool_probe.h"

/* Runs a job, a blocking one where [blocking] (rig_pool.h). */
static void run_job(int blocking, int threads, int64_t total, int64_t chunks,
                    rig_pool_body body, void *ctx) {
  if (blocking)
    rig_pool_run_blocking(threads, total, chunks, body, ctx);
  else
    rig_pool_run(threads, total, chunks, body, ctx);
}

/* Time */

static void spin_ns(int64_t ns) {
  int64_t end = now_ns() + ns;
  while (now_ns() < end) {
  }
}

/* Recorded jobs */

typedef struct {
  int64_t lo, hi;
  int worker;
  pthread_t thread;
} call;

typedef struct {
  call *calls; /* in the order the calls began */
  int64_t cap;
  _Atomic int64_t n;
  _Atomic int *busy; /* per worker index: a call is running */
  int slots;
  _Atomic int overlaps;
} record_job;

static void record(int64_t lo, int64_t hi, int worker, void *ctx) {
  record_job *j = ctx;
  int tracked = worker >= 0 && worker < j->slots;
  if (tracked && atomic_exchange(&j->busy[worker], 1))
    atomic_fetch_add(&j->overlaps, 1);
  int64_t k = atomic_fetch_add(&j->n, 1);
  if (k < j->cap)
    j->calls[k] = (call){lo, hi, worker, pthread_self()};
  /* Long enough that several threads take part and an overlap shows. */
  spin_ns(1000);
  if (tracked)
    atomic_store(&j->busy[worker], 0);
}

static const int64_t max_recorded = INT64_C(1) << 20;

/* [rig_pool_test_record blocking threads total chunks] is (calls, count,
   overlaps) of that job, a blocking one where [blocking]: the
   calls as (lo, hi, worker, thread) in the order they began, [thread]
   numbering the threads in order of their first call, the caller's 0; the
   number of calls; the calls that began while another of their worker ran. */
value rig_pool_test_record(value v_blocking, value v_threads, value v_total,
                           value v_chunks) {
  CAMLparam4(v_blocking, v_threads, v_total, v_chunks);
  CAMLlocal4(result, calls, entry, bound);
  int threads = Int_val(v_threads);
  int64_t total = Int64_val(v_total), chunks = Int64_val(v_chunks);
  int64_t cap = 0;
  if (total > 0) {
    cap = chunks < 1 ? 1 : chunks;
    if (cap > total)
      cap = total;
  }
  if (cap > max_recorded)
    caml_invalid_argument("rig_pool_test_record: too many chunks");
  /* A worker's index is below the job's threads, at most its chunks. */
  int slots = (int)cap + 1;
  record_job j = {calloc((size_t)cap + 1, sizeof(call)),      cap,   0,
                  calloc((size_t)slots, sizeof(_Atomic int)), slots, 0};
  pthread_t *seen = malloc(((size_t)cap + 1) * sizeof(pthread_t));
  if (j.calls == NULL || j.busy == NULL || seen == NULL) {
    free(j.calls);
    free((void *)j.busy);
    free(seen);
    caml_raise_out_of_memory();
  }
  seen[0] = pthread_self();
  caml_enter_blocking_section();
  run_job(Bool_val(v_blocking), threads, total, chunks, record, &j);
  caml_leave_blocking_section();
  int64_t n = atomic_load(&j.n), kept = n < cap ? n : cap;
  int nseen = 1;
  calls = caml_alloc((mlsize_t)kept, 0);
  for (int64_t k = 0; k < kept; k++) {
    call c = j.calls[k];
    int id = 0;
    while (id < nseen && !pthread_equal(seen[id], c.thread))
      id++;
    if (id == nseen)
      seen[nseen++] = c.thread;
    entry = caml_alloc_tuple(4);
    bound = caml_copy_int64(c.lo);
    Store_field(entry, 0, bound);
    bound = caml_copy_int64(c.hi);
    Store_field(entry, 1, bound);
    Store_field(entry, 2, Val_int(c.worker));
    Store_field(entry, 3, Val_int(id));
    Store_field(calls, k, entry);
  }
  free(j.calls);
  free((void *)j.busy);
  free(seen);
  result = caml_alloc_tuple(3);
  Store_field(result, 0, calls);
  Store_field(result, 1, Val_long(n));
  Store_field(result, 2, Val_int(atomic_load(&j.overlaps)));
  CAMLreturn(result);
}

/* Visibility */

#define COPY_UNITS 4096
#define COPY_CHUNKS 64

typedef struct {
  const int64_t *in;
  int64_t *out;
  int64_t job;
  _Atomic int64_t *misses;
} copy_job;

/* Reads the caller's [in] and writes [out], both plain memory. */
static void copy(int64_t lo, int64_t hi, int worker, void *ctx) {
  (void)worker;
  copy_job *j = ctx;
  int64_t misses = 0;
  for (int64_t i = lo; i < hi; i++) {
    if (j->in[i] != j->job + i)
      misses++;
    j->out[i] = j->job + i + 1;
  }
  if (misses > 0)
    atomic_fetch_add(j->misses, misses);
}

/* [rig_pool_test_visibility blocking jobs threads] runs [jobs] jobs, blocking
   ones where [blocking], each over values the caller writes just before it,
   and is (the values bodies read stale, the values the caller read stale
   after a job). */
value rig_pool_test_visibility(value v_blocking, value v_jobs,
                               value v_threads) {
  CAMLparam3(v_blocking, v_jobs, v_threads);
  int blocking = Bool_val(v_blocking);
  CAMLlocal1(result);
  int64_t jobs = Long_val(v_jobs);
  int threads = Int_val(v_threads);
  int64_t *in = malloc(COPY_UNITS * sizeof(int64_t));
  int64_t *out = malloc(COPY_UNITS * sizeof(int64_t));
  if (in == NULL || out == NULL) {
    free(in);
    free(out);
    caml_raise_out_of_memory();
  }
  _Atomic int64_t body_misses = 0;
  int64_t caller_misses = 0;
  caml_enter_blocking_section();
  for (int64_t k = 0; k < jobs; k++) {
    for (int64_t i = 0; i < COPY_UNITS; i++)
      in[i] = k + i;
    copy_job j = {in, out, k, &body_misses};
    run_job(blocking, threads, COPY_UNITS, COPY_CHUNKS, copy, &j);
    for (int64_t i = 0; i < COPY_UNITS; i++)
      if (out[i] != k + i + 1)
        caller_misses++;
  }
  caml_leave_blocking_section();
  free(in);
  free(out);
  result = caml_alloc_tuple(2);
  Store_field(result, 0, Val_long(atomic_load(&body_misses)));
  Store_field(result, 1, Val_long(caller_misses));
  CAMLreturn(result);
}

/* Nested jobs */

#define MAX_INNER 64

typedef struct {
  pthread_t thread; /* the outer body's */
  _Atomic int *units;
  _Atomic int64_t calls, *misplaced;
} inner_job;

static void inner(int64_t lo, int64_t hi, int worker, void *ctx) {
  inner_job *j = ctx;
  atomic_fetch_add(&j->calls, 1);
  if (worker != 0 || !pthread_equal(pthread_self(), j->thread))
    atomic_fetch_add(j->misplaced, 1);
  for (int64_t i = lo; i < hi; i++)
    atomic_fetch_add(&j->units[i], 1);
}

typedef struct {
  int threads, inner_blocking;
  int64_t inner_units;
  _Atomic int64_t outer_units, split, misplaced, unit_errors;
} outer_job;

/* Begins a job of one unit per chunk, and counts whether it ran in one call
   and its units not run once. */
static void outer(int64_t lo, int64_t hi, int worker, void *ctx) {
  (void)worker;
  outer_job *j = ctx;
  atomic_fetch_add(&j->outer_units, hi - lo);
  _Atomic int units[MAX_INNER] = {0};
  inner_job ij = {pthread_self(), units, 0, &j->misplaced};
  run_job(j->inner_blocking, j->threads, j->inner_units, j->inner_units, inner,
          &ij);
  if (atomic_load(&ij.calls) != 1)
    atomic_fetch_add(&j->split, 1);
  for (int64_t i = 0; i < j->inner_units; i++)
    if (atomic_load(&units[i]) != 1)
      atomic_fetch_add(&j->unit_errors, 1);
}

/* [rig_pool_test_nested outer_blocking inner_blocking threads outer inner]
   runs a job of [outer] chunks of one unit on [threads] threads, whose every
   body begins a job of [inner] chunks of one unit on [threads] threads, each
   job a blocking one where its flag says. It is (outer units run, inner jobs
   not run in one call, inner calls off their outer body's thread or not
   worker 0, inner units not run once). */
value rig_pool_test_nested(value v_outer_blocking, value v_inner_blocking,
                           value v_threads, value v_outer, value v_inner) {
  CAMLparam5(v_outer_blocking, v_inner_blocking, v_threads, v_outer, v_inner);
  CAMLlocal1(result);
  int64_t inner_units = Long_val(v_inner);
  if (inner_units < 0 || inner_units > MAX_INNER)
    caml_invalid_argument("rig_pool_test_nested: inner");
  outer_job j = {Int_val(v_threads), Bool_val(v_inner_blocking), inner_units,
                 0, 0, 0, 0};
  int64_t outer_units = Long_val(v_outer);
  caml_enter_blocking_section();
  run_job(Bool_val(v_outer_blocking), j.threads, outer_units, outer_units,
          outer, &j);
  caml_leave_blocking_section();
  result = caml_alloc_tuple(4);
  Store_field(result, 0, Val_long(atomic_load(&j.outer_units)));
  Store_field(result, 1, Val_long(atomic_load(&j.split)));
  Store_field(result, 2, Val_long(atomic_load(&j.misplaced)));
  Store_field(result, 3, Val_long(atomic_load(&j.unit_errors)));
  CAMLreturn(result);
}

/* Balance */

typedef struct {
  int64_t chunks;
  _Atomic int64_t done;
  int balanced;
} balance_job;

/* The call that runs unit 0 lasts until every unit after its range has run:
   only a thread other than its own can run them. */
static void balance(int64_t lo, int64_t hi, int worker, void *ctx) {
  (void)worker;
  balance_job *j = ctx;
  if (lo != 0) {
    atomic_fetch_add(&j->done, hi - lo);
    return;
  }
  int64_t rest = j->chunks - hi, deadline = now_ns() + patience();
  while (atomic_load(&j->done) < rest && now_ns() < deadline) {
  }
  j->balanced = rest > 0 && atomic_load(&j->done) == rest;
}

/* [rig_pool_test_balance chunks] runs a job of [chunks] chunks of one unit on
   two threads, whose call that runs unit 0 lasts until the units after it
   have run, and is whether they ran while it lasted. */
value rig_pool_test_balance(value v_chunks) {
  balance_job j = {Long_val(v_chunks), 0, 0};
  caml_enter_blocking_section();
  rig_pool_run(2, j.chunks, j.chunks, balance, &j);
  caml_leave_blocking_section();
  return Val_bool(j.balanced);
}

/* First calls */

typedef struct {
  int threads;
  _Atomic int64_t *first; /* per worker: its first call's lo, or -1 */
  pthread_mutex_t m;
  pthread_cond_t all; /* broadcast once every thread arrived */
  int arrived;        /* under [m] */
  uint64_t deadline;
} first_job;

/* A worker's first call waits until every thread of the job began one, so
   no thread claims twice before each claimed once. It sleeps meanwhile: a
   job may have more threads than the cores free, and the threads it waits
   for need its core, which a yield gives away only if the system's
   scheduler chooses to. */
static void first_call(int64_t lo, int64_t hi, int worker, void *ctx) {
  (void)hi;
  first_job *j = ctx;
  int64_t none = -1;
  if (worker < 0 || worker >= j->threads ||
      !atomic_compare_exchange_strong(&j->first[worker], &none, lo))
    return;
  pthread_mutex_lock(&j->m);
  if (++j->arrived == j->threads) rig_cond_broadcast(&j->all);
  int late = 0;
  while (j->arrived < j->threads && !late)
    late = rig_cond_wait_until(&j->all, &j->m, j->deadline);
  pthread_mutex_unlock(&j->m);
}

/* [rig_pool_test_first_calls blocking threads total chunks] runs that job,
   a blocking one where [blocking], whose threads' first calls wait for each
   other, and is each worker's first call's lo, -1 for a worker that made
   none within the probe's patience. */
value rig_pool_test_first_calls(value v_blocking, value v_threads,
                                value v_total, value v_chunks) {
  CAMLparam4(v_blocking, v_threads, v_total, v_chunks);
  CAMLlocal2(result, lo);
  int threads = Int_val(v_threads);
  if (threads < 1)
    caml_invalid_argument("rig_pool_test_first_calls: no thread");
  first_job j = {.threads = threads,
                 .first = malloc((size_t)threads * sizeof(_Atomic int64_t)),
                 .deadline = (uint64_t)(now_ns() + patience())};
  if (j.first == NULL) caml_raise_out_of_memory();
  for (int w = 0; w < threads; w++) atomic_init(&j.first[w], -1);
  pthread_mutex_init(&j.m, NULL);
  rig_cond_init(&j.all);
  caml_enter_blocking_section();
  run_job(Bool_val(v_blocking), threads, Int64_val(v_total),
          Int64_val(v_chunks), first_call, &j);
  caml_leave_blocking_section();
  result = caml_alloc((mlsize_t)threads, 0);
  for (int w = 0; w < threads; w++) {
    lo = caml_copy_int64(atomic_load(&j.first[w]));
    Store_field(result, w, lo);
  }
  pthread_cond_destroy(&j.all);
  pthread_mutex_destroy(&j.m);
  free((void *)j.first);
  CAMLreturn(result);
}

/* Held and counted jobs, observed from another domain */

static _Atomic int hold_arrived, hold_released;
static _Atomic int64_t counted_calls;

/* Every chunk waits for [rig_pool_test_hold_release]; with [only_worker], the
   two chunks first meet, then the worker's alone waits. */
static void hold(int64_t lo, int64_t hi, int worker, void *ctx) {
  (void)lo;
  (void)hi;
  int only_worker = *(int *)ctx;
  atomic_fetch_add(&hold_arrived, 1);
  int64_t deadline = now_ns() + patience();
  if (only_worker) {
    while (atomic_load(&hold_arrived) < 2 && now_ns() < deadline) {
    }
    if (worker == 0)
      return;
  }
  while (!atomic_load(&hold_released) && now_ns() < deadline) {
  }
}

value rig_pool_test_reset(value unit) {
  (void)unit;
  atomic_store(&hold_arrived, 0);
  atomic_store(&hold_released, 0);
  atomic_store(&counted_calls, 0);
  return Val_unit;
}

/* [rig_pool_test_hold blocking only_worker] runs a job of two chunks on two
   threads that [hold]s, a blocking one where [blocking], and is whether it
   was released before patience ran out. */
value rig_pool_test_hold(value v_blocking, value v_only_worker) {
  int only_worker = Bool_val(v_only_worker);
  int blocking = Bool_val(v_blocking);
  caml_enter_blocking_section();
  run_job(blocking, 2, 2, 2, hold, &only_worker);
  caml_leave_blocking_section();
  return Val_bool(atomic_load(&hold_released));
}

value rig_pool_test_hold_arrived(value unit) {
  (void)unit;
  return Val_int(atomic_load(&hold_arrived));
}

value rig_pool_test_hold_release(value unit) {
  (void)unit;
  atomic_store(&hold_released, 1);
  return Val_unit;
}

static void counted(int64_t lo, int64_t hi, int worker, void *ctx) {
  (void)lo;
  (void)hi;
  (void)worker;
  (void)ctx;
  atomic_fetch_add(&counted_calls, 1);
}

value rig_pool_test_counted(value v_blocking, value v_threads, value v_total,
                            value v_chunks) {
  int blocking = Bool_val(v_blocking), threads = Int_val(v_threads);
  int64_t total = Int64_val(v_total), chunks = Int64_val(v_chunks);
  caml_enter_blocking_section();
  run_job(blocking, threads, total, chunks, counted, NULL);
  caml_leave_blocking_section();
  return Val_unit;
}

/* The two chunks wait for each other: they meet only if two threads run
   them at once. */
static void meet(int64_t lo, int64_t hi, int worker, void *ctx) {
  (void)lo;
  (void)hi;
  (void)worker;
  _Atomic int *arrived = ctx;
  atomic_fetch_add(arrived, 1);
  int64_t deadline = now_ns() + patience();
  while (atomic_load(arrived) < 2 && now_ns() < deadline) {
  }
}

/* [rig_pool_test_meet blocking] runs a job of two chunks on two threads that
   [meet], a blocking one where [blocking], and is whether they met. */
value rig_pool_test_meet(value v_blocking) {
  int blocking = Bool_val(v_blocking);
  _Atomic int arrived = 0;
  caml_enter_blocking_section();
  run_job(blocking, 2, 2, 2, meet, (void *)&arrived);
  caml_leave_blocking_section();
  return Val_bool(atomic_load(&arrived) == 2);
}

value rig_pool_test_counted_calls(value unit) {
  (void)unit;
  return Val_long(atomic_load(&counted_calls));
}

/* Waits within a job */

/* Steps that calls claim in order, step s waiting until [progress] is s,
   then bringing it to s + 1; every [slow_every]-th step, where that is
   not 0, takes SLOW_NS first, 20 times the pool's spin, so that the
   waiter on it sleeps. [wrong] counts the steps that found [progress]
   other than s after their wait. */
typedef struct {
  _Atomic int64_t next;
  int64_t steps, slow_every;
  int64_t progress;
  _Atomic int64_t wrong;
} chain;

#define SLOW_NS 2000000

static void chain_body(int64_t lo, int64_t hi, int worker, void *ctx) {
  (void)lo;
  (void)hi;
  (void)worker;
  chain *c = ctx;
  for (int64_t s; (s = atomic_fetch_add(&c->next, 1)) < c->steps;) {
    rig_pool_wait(&c->progress, s);
    if (c->slow_every > 0 && s % c->slow_every == 0) spin_ns(SLOW_NS);
    if (__atomic_add_fetch(&c->progress, 1, __ATOMIC_SEQ_CST) != s + 1)
      atomic_fetch_add(&c->wrong, 1);
    rig_pool_wake();
  }
}

/* [rig_pool_test_chain threads steps slow_every] runs a compute job of
   [threads] chunks on [threads] threads whose calls claim a [chain]'s
   steps, and is (the steps run, the steps that found [progress] wrong). */
value rig_pool_test_chain(value v_threads, value v_steps, value v_slow_every) {
  CAMLparam3(v_threads, v_steps, v_slow_every);
  CAMLlocal1(r);
  int threads = Int_val(v_threads);
  chain c = {.steps = Long_val(v_steps), .slow_every = Long_val(v_slow_every)};
  caml_enter_blocking_section();
  rig_pool_run(threads, threads, threads, chain_body, &c);
  caml_leave_blocking_section();
  r = caml_alloc_tuple(2);
  Store_field(r, 0, Val_long(c.progress));
  Store_field(r, 1, Val_long(atomic_load(&c.wrong)));
  CAMLreturn(r);
}

/* Thread ends */

/* The arguments of the drops that ran, in their order; a drop that could
   not register another records -1. */
#define MOST_DROPS 64
static intptr_t dropped[MOST_DROPS];
static int ran;

static void record_drop(void *v) {
  if (ran < MOST_DROPS) dropped[ran++] = (intptr_t)v;
}

/* Chained drop [d] records 1000 + d, then registers chained drop d - 1,
   down to 1. */
static void chained(void *v) {
  intptr_t d = (intptr_t)v;
  record_drop((void *)(1000 + d));
  if (d > 1 && !rig_pool_at_thread_exit(chained, (void *)(d - 1)))
    record_drop((void *)-1);
}

typedef struct {
  int drops, depth, registered;
} ender;

static void *register_drops(void *arg) {
  ender *e = arg;
  for (int i = 1; i <= e->drops; i++)
    e->registered += rig_pool_at_thread_exit(record_drop, (void *)(intptr_t)i);
  if (e->depth > 0)
    e->registered +=
        rig_pool_at_thread_exit(chained, (void *)(intptr_t)e->depth);
  return NULL;
}

/* [rig_pool_test_at_thread_exit drops depth] runs a thread that registers
   [drops] drops, the i-th recording i, then, where [depth] > 0, chained
   drop [depth], and waits for the thread's end. It is (the registrations
   that answered 1, the records in the order the drops ran); -1
   registrations where the thread could not be made. */
value rig_pool_test_at_thread_exit(value v_drops, value v_depth) {
  CAMLparam2(v_drops, v_depth);
  CAMLlocal2(r, order);
  ender e = {Int_val(v_drops), Int_val(v_depth), 0};
  ran = 0;
  pthread_t t;
  caml_enter_blocking_section();
  int made = pthread_create(&t, NULL, register_drops, &e) == 0;
  if (made) pthread_join(t, NULL);
  caml_leave_blocking_section();
  order = caml_alloc(ran, 0);
  for (int i = 0; i < ran; i++) Store_field(order, i, Val_long(dropped[i]));
  r = caml_alloc_tuple(2);
  Store_field(r, 0, Val_int(made ? e.registered : -1));
  Store_field(r, 1, order);
  CAMLreturn(r);
}

/* The host */

value rig_pool_test_cgroup_cpus(value v_root) {
  return Val_long(rig_pool_cgroup_cpus(String_val(v_root)));
}

value rig_pool_test_performance_cpus(value v_root, value v_cpus) {
  long n = (long)Wosize_val(v_cpus);
  int *cpus = malloc((size_t)(n > 0 ? n : 1) * sizeof *cpus);
  if (cpus == NULL) caml_raise_out_of_memory();
  for (long i = 0; i < n; i++) cpus[i] = Int_val(Field(v_cpus, i));
  long count = rig_pool_performance_cpus(String_val(v_root), cpus, n);
  free(cpus);
  return Val_long(count);
}

/* [rig_pool_test_sysctl name] is the integer [name] reads, or -1. */
value rig_pool_test_sysctl(value v_name) {
#if defined(__APPLE__)
  int n;
  size_t len = sizeof n;
  if (sysctlbyname(String_val(v_name), &n, &len, NULL, 0) == 0)
    return Val_int(n);
#else
  (void)v_name;
#endif
  return Val_int(-1);
}

/* [rig_pool_test_active_processors ()] is the processors active in every
   group, or -1 off Windows. */
value rig_pool_test_active_processors(value unit) {
  (void)unit;
#if defined(_WIN32)
  return Val_long((long)GetActiveProcessorCount(ALL_PROCESSOR_GROUPS));
#else
  return Val_int(-1);
#endif
}

/* [rig_pool_test_pinned_cores ()] pins the calling thread to one CPU of its
   affinity, reads rig_pool_cores, restores the affinity, reads it again:
   (first, second), or (-1, -1) where affinity is not Linux's. */
value rig_pool_test_pinned_cores(value unit) {
  CAMLparam1(unit);
  CAMLlocal1(result);
  int first = -1, second = -1;
#if defined(__linux__)
  cpu_set_t all, one;
  if (sched_getaffinity(0, sizeof all, &all) == 0) {
    CPU_ZERO(&one);
    for (int i = 0; i < CPU_SETSIZE; i++)
      if (CPU_ISSET(i, &all)) {
        CPU_SET(i, &one);
        break;
      }
    if (sched_setaffinity(0, sizeof one, &one) == 0) {
      first = rig_pool_cores();
      sched_setaffinity(0, sizeof all, &all);
      second = rig_pool_cores();
    }
  }
#endif
  result = caml_alloc_tuple(2);
  Store_field(result, 0, Val_int(first));
  Store_field(result, 1, Val_int(second));
  CAMLreturn(result);
}

/* Whether GCC compiled this C with AddressSanitizer. Clang's runtime takes
   its allocator's locks across fork; GCC 14's takes none. */
value rig_pool_test_gcc_asan(value unit) {
  (void)unit;
#if defined(__SANITIZE_ADDRESS__) && !defined(__clang__)
  return Val_true;
#else
  return Val_false;
#endif
}
