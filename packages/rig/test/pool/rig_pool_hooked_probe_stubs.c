/*---------------------------------------------------------------------------
   Copyright (c) 2026 The Raven authors. All rights reserved.
   SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*/

/* Interleavings of the pool's protocol, held. The pool's hook points
   (rig_pool.h) call [hook], set when this library loads, before any job: a
   scenario makes it hold the caller and chosen workers until each other's
   events, so the timeline in the scenario's comment is the one that runs.
   Every wait of a scenario gives up at its deadline, [patience]
   (rig_pool_probe.h) after it began: the scenario then answers the first
   event a wait gave up on, its later waits giving up at once, and ends
   before the test's limit. The pool's callocs go through
   [refusing_calloc], which refuses one on request, as a host out of memory
   does. POSIX only: scenarios fork, and workers are told apart by their
   pthread_t. */

#define _GNU_SOURCE

#include <caml/alloc.h>
#include <caml/memory.h>
#include <caml/mlvalues.h>
#include <caml/signals.h>

#include <errno.h>
#include <pthread.h>
#include <sched.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <sys/wait.h>
#include <unistd.h>

#include "rig_pool.h"
#include "rig_pool_probe.h"

/* The calloc that answers NULL [refused] calls from now, once. The pool's
   callocs run on one thread, the one making the pool under its init mutex,
   so a load and a decrement in turn count them. */
static _Atomic int refused;

static void *refusing_calloc(size_t n, size_t size) {
  if (atomic_load(&refused) > 0 && atomic_fetch_sub(&refused, 1) == 1)
    return NULL;
  return calloc(n, size);
}

/* Workers by thread: a mapping job has each worker record its thread. A
   thread not among them is a caller, worker 0. */

enum { max_mapped = 64 };
static pthread_t worker_threads[max_mapped];
static _Atomic int mapped; /* worker_threads[1, mapped) are known */

static int who(void) {
  pthread_t self = pthread_self();
  int n = atomic_load(&mapped);
  for (int w = 1; w < n; w++)
    if (pthread_equal(worker_threads[w], self)) return w;
  return 0;
}

/* Events */

typedef enum {
  w_loaded,
  n_returned,
  w_added,
  n1_opened,
  n1_closed,
  w_undoing,
  n1_returned,
  w_entered,
  w_left,
  w_claimed,
  caller_waiting,
  w_subbed,
  w_decided,
  gen_stored,
  w_bit,
  forked,
  body_began,
  body_done,
  asleep,
  w2_parking,
  j_closed,
  w_parked,
  x_began,
  y_taking,
  y_seen,
  first_held,
  l_parking,
  l_counted,
  l_read,
  l_stored,
  j_done,
  y_read,
  y_holding,
  events
} event;

static const char *event_names[events] = {
    "the worker's load of an open job",
    "job N's return",
    "the worker's add to a closed job",
    "job N+1's opening",
    "job N+1's close",
    "the worker's undo",
    "job N+1's return",
    "the worker's entry",
    "the worker's leave",
    "the worker's claim",
    "the caller's wait",
    "the worker's leave while the caller held",
    "the worker's decision to park",
    "the job's publication",
    "the worker's parked bit",
    "the fork",
    "the job's body",
    "the body's end",
    "the workers' sleep",
    "worker 2's parking",
    "the job's close",
    "the worker's park",
    "the first job's chunk",
    "the second job's take",
    "the look at the second job's caller",
    "the first count's hold",
    "the waiter's park",
    "the waiter's count among the sleepers",
    "the waker's read of a sleeper",
    "the waker's store and wake",
    "the job's end",
    "the other thread's read of a sleeper",
    "the other thread's hold of the sleepers' mutex",
};

static _Atomic int signalled[events];
static _Atomic int order[events]; /* the order events were signalled in */
static _Atomic int order_next;
static _Atomic int timed_out = -1; /* the first event a wait gave up on */
static _Atomic int64_t deadline;   /* the scenario's, set by [begin] */
static _Atomic int64_t left_at;    /* worker_parks: the worker's last leave */
static _Atomic int64_t parked_at;  /* and its park after it */

static int past(void) { return now_ns() > atomic_load(&deadline); }

static void sig(event e) {
  atomic_store(&order[e], atomic_fetch_add(&order_next, 1) + 1);
  atomic_store(&signalled[e], 1);
}

/* Whether [e] was signalled by [until], a time of now_ns. */
static int await_until(event e, int64_t until) {
  while (!atomic_load(&signalled[e])) {
    if (now_ns() > until) return 0;
    sched_yield();
  }
  return 1;
}

/* Records [e] as the first event a wait gave up on. */
static void gave_up(event e) {
  int none = -1;
  atomic_compare_exchange_strong(&timed_out, &none, (int)e);
}

/* Waits for [e]; past the deadline, records it and lets the thread go on, so
   a scenario that cannot hold ends and answers instead of hanging. */
static void await(event e) {
  if (!await_until(e, atomic_load(&deadline))) gave_up(e);
}

/* Scenarios and their hooks */

typedef enum {
  none,
  stale_first,
  stale_next,
  late_first,
  late_next,
  caller_sleep,
  caller_held,
  wake_bit,
  wake_decided,
  narrow,
  falling_asleep,
  narrow_wake,
  caller_closes,
  worker_parks,
  fork_parked,
  take_wait,
  first_counting,
  lot_counted_first,
  lot_store_first,
  lot_fork,
} phase;

static _Atomic int current = none;
/* falling_asleep's rounds: the round in the high 32 bits, begun as its job's
   caller runs its first chunk, and bit w of the low 32 set once worker w parks
   within it. */
static _Atomic uint64_t sleeps;
static _Atomic int target; /* the worker a scenario holds */
static _Atomic int go;      /* the caller's hooks act only once set */
static _Atomic int entered; /* the target entered a job it must not */
static uint64_t inside_at_close;

/* A worker's hook that holds it with the parking mutex acts only while
   armed, and disarms as it acts: a job run meanwhile would wait for that
   mutex forever. */
static _Atomic int armed;
static int take_arm(void) { return atomic_exchange(&armed, 0) == 1; }

/* While [gated], the target waits at its decision to park, where it holds
   nothing, so its next park comes after the scenario armed it (await_park).
   Past the deadline it goes on, as [await] does. */
static _Atomic int gated;

static void hold_at_gate(void) {
  while (atomic_load(&gated) && !past()) sched_yield();
}

/* Whether the calling thread is worker 1 of the scenario's job of two
   threads: compute worker 1, or a blocking worker, which [who] maps to 0 as
   it does the job's caller, [the_caller]. */
static pthread_t the_caller;

static int second(void) {
  int id = who();
  return id == 1 || (id == 0 && !pthread_equal(pthread_self(), the_caller));
}

static _Atomic int once_flags[events];
static int once(event e) { return atomic_exchange(&once_flags[e], 1) == 0; }

/* The thread that begins take_wait's second job, which it records before
   the job. */
static pthread_t taker_thread;
static _Atomic int taker_known;

static int is_taker(void) {
  return atomic_load(&taker_known) &&
         pthread_equal(taker_thread, pthread_self());
}

/* The first count holds once, at its point, until the fork. */
static _Atomic int first_hold;

/* The thread that wakes from outside lot_fork's job, which it records
   before its wake. */
static pthread_t outsider_thread;
static _Atomic int outsider_known;

static int is_outsider(void) {
  return atomic_load(&outsider_known) &&
         pthread_equal(outsider_thread, pthread_self());
}

/* The lot's scenarios. Only a waiter reaches LOT_PARK and LOT_COUNTED,
   only a waker LOT_WAKE and LOT_WAKING. */
static void lot_hook(int ph, rig_pool_point at) {
  if (ph == lot_counted_first) {
    if (at == RIG_POOL_AT_LOT_COUNTED && once(l_counted)) {
      sig(l_counted);
      await(l_read);
    } else if (at == RIG_POOL_AT_LOT_WAKE && once(l_read))
      sig(l_read);
  } else if (ph == lot_store_first) {
    if (at == RIG_POOL_AT_LOT_PARK && once(l_parking)) {
      sig(l_parking);
      await(l_stored);
    } else if (at == RIG_POOL_AT_LOT_COUNTED && once(l_counted))
      sig(l_counted);
  } else if (is_outsider()) {
    if (at == RIG_POOL_AT_LOT_WAKE && once(y_read)) {
      sig(y_read);
      await(j_done);
    } else if (at == RIG_POOL_AT_LOT_WAKING && once(y_holding)) {
      sig(y_holding);
      await(forked);
    }
  } else if (at == RIG_POOL_AT_LOT_COUNTED && once(l_counted))
    sig(l_counted);
}

/* await_asleep's jobs: a worker's park marks the round it read. A park read
   before a round began fails its exchange once the round begins, and marks
   none. */
static void falling_asleep_hook(rig_pool_point at) {
  int id = who();
  if (at != RIG_POOL_AT_PARKING || id < 1 || id >= 32) return;
  uint64_t was = atomic_load(&sleeps), round = was >> 32;
  int marked = 0;
  while (!marked && was >> 32 == round)
    marked =
        atomic_compare_exchange_weak(&sleeps, &was, was | (uint64_t)1 << id);
}

static void hook(rig_pool_point at) {
  int ph = atomic_load(&current);
  if (ph == none) return;
  if (ph == lot_counted_first || ph == lot_store_first || ph == lot_fork) {
    lot_hook(ph, at);
    return;
  }
  if (ph == falling_asleep) {
    falling_asleep_hook(at);
    return;
  }
  if (ph == first_counting && at == RIG_POOL_AT_COUNTING) {
    if (atomic_exchange(&first_hold, 0)) {
      sig(first_held);
      await(forked);
    }
    return;
  }
  int id = who();
  int caller = id == 0;
  if (caller && !atomic_load(&go)) return;
  int mine = id == target;
  if (at == RIG_POOL_AT_PARK && mine) hold_at_gate();
  switch (ph) {
  case stale_first:
    if (at == RIG_POOL_AT_ENTER_OPEN && mine && once(w_loaded)) {
      sig(w_loaded);
      await(n_returned);
    } else if (at == RIG_POOL_AT_CLAIMED && caller)
      await(w_loaded);
    else if (at == RIG_POOL_AT_ENTER_REFUSED && mine && once(w_added)) {
      sig(w_added);
      await(n1_closed);
      sig(w_undoing);
    } else if (at == RIG_POOL_AT_ENTERED && mine)
      atomic_store(&entered, 1);
    break;
  case stale_next:
    if (at == RIG_POOL_AT_CLOSED && caller) {
      inside_at_close = rig_pool_inside();
      sig(n1_closed);
    } else if (at == RIG_POOL_AT_ENTERED && mine)
      atomic_store(&entered, 1);
    break;
  case late_first:
    if (at == RIG_POOL_AT_ENTER_OPEN && mine && once(w_loaded)) {
      sig(w_loaded);
      await(n1_opened);
    } else if (at == RIG_POOL_AT_CLAIMED && caller)
      await(w_loaded);
    break;
  case late_next:
    if (at == RIG_POOL_AT_OPENED && caller) {
      sig(n1_opened);
      await(w_left);
    } else if (at == RIG_POOL_AT_ENTERED && mine)
      sig(w_entered);
    else if (at == RIG_POOL_AT_LEFT && mine && once(w_left))
      sig(w_left);
    break;
  case caller_sleep:
  case caller_held:
    if (at == RIG_POOL_AT_CHUNK && id == 1 && once(w_claimed))
      sig(w_claimed);
    else if (at == RIG_POOL_AT_WAITING && caller && once(caller_waiting)) {
      sig(caller_waiting);
      if (ph == caller_held) await(w_subbed);
    } else if (at == RIG_POOL_AT_LEFT && id == 1 &&
               atomic_load(&signalled[w_claimed]) && once(w_subbed))
      sig(w_subbed);
    break;
  case wake_bit:
    if (at == RIG_POOL_AT_PARKING && mine && take_arm()) {
      sig(w_bit);
      await(gen_stored);
    } else if (at == RIG_POOL_AT_PUBLISHED && caller)
      sig(gen_stored);
    break;
  case wake_decided:
    if (at == RIG_POOL_AT_PARK && mine && take_arm()) {
      sig(w_decided);
      await(gen_stored);
    } else if (at == RIG_POOL_AT_PUBLISHED && caller && once(gen_stored)) {
      sig(gen_stored);
      await(w_bit);
    } else if (at == RIG_POOL_AT_PARKING && mine &&
               atomic_load(&signalled[w_decided]) && once(w_bit))
      sig(w_bit);
    break;
  case narrow:
    if (at == RIG_POOL_AT_PARKING && mine && once(w_bit)) sig(w_bit);
    break;
  case narrow_wake:
    if (at == RIG_POOL_AT_PARKING && id == 2) sig(w2_parking);
    break;
  case caller_closes:
    if (at == RIG_POOL_AT_CHUNK && second() && once(w_claimed))
      sig(w_claimed);
    else if (at == RIG_POOL_AT_CLOSED && caller) {
      sig(j_closed);
      await(w_left);
    } else if (at == RIG_POOL_AT_LEFT && second() &&
               atomic_load(&signalled[w_claimed]) && once(w_left))
      sig(w_left);
    else if (at == RIG_POOL_AT_WAITING && caller)
      sig(caller_waiting);
    break;
  case worker_parks:
    /* A blocking worker maps to no compute worker's id. Its park before its
       first job, from the pool's first generation, follows no leave. */
    if (at == RIG_POOL_AT_LEFT && id == 0)
      atomic_store(&left_at, now_ns());
    else if (at == RIG_POOL_AT_PARK && id == 0 && atomic_load(&left_at) != 0) {
      atomic_store(&parked_at, now_ns());
      sig(w_parked);
    }
    break;
  case fork_parked:
    if (at == RIG_POOL_AT_PARKING && mine && take_arm()) {
      sig(w_bit);
      await(forked);
    }
    break;
  case take_wait:
    if (at == RIG_POOL_AT_TAKING && is_taker()) sig(y_taking);
    break;
  }
}

/* Set as the library loads, before any job, as rig_pool.h asks. */
__attribute__((constructor)) static void install(void) {
  rig_pool_set_hook(hook);
  rig_pool_set_calloc(refusing_calloc);
}

/* Tallies: jobs whose bodies count what ran where */

enum { max_chunks = 64 };

typedef struct {
  int64_t total, chunks;
  _Atomic int runs[max_chunks];   /* calls that ran chunk i */
  _Atomic int on[max_chunks];     /* the worker that ran chunk i */
  _Atomic int worked[max_mapped]; /* whether worker w ran a chunk */
  int holder;                     /* a worker whose chunks last until */
  event hold_for;                 /* this event, by default the caller's
                                     wait */
  int awaited;                    /* others' chunks wait until it worked */
  int signals;                    /* the first chunk signals body_began */
  _Atomic int signalled_body;
  int holds; /* its chunks wait for y_seen, the first signalling x_began */
  int opens_round; /* the caller's first chunk begins a round of [sleeps], and
                      the others' chunks wait until it has */
  _Atomic int round_open;
} tally;

static void body(int64_t lo, int64_t hi, int w, void *ctx) {
  tally *j = ctx;
  if (j->opens_round && w == 0 && !atomic_load(&j->round_open)) {
    atomic_store(&sleeps, ((atomic_load(&sleeps) >> 32) + 1) << 32);
    atomic_store(&j->round_open, 1);
  }
  if (j->opens_round && w != 0)
    while (!atomic_load(&j->round_open) && !past()) sched_yield();
  for (int64_t i = 0; i < j->chunks; i++)
    if (i * j->total / j->chunks >= lo &&
        (i + 1) * j->total / j->chunks <= hi) {
      atomic_fetch_add(&j->runs[i], 1);
      atomic_store(&j->on[i], w);
    }
  if (w < max_mapped) atomic_store(&j->worked[w], 1);
  if (w == j->holder) await(j->hold_for);
  if (j->awaited > 0 && w != j->awaited)
    while (!atomic_load(&j->worked[j->awaited]) && !past()) sched_yield();
  if (j->holds) {
    if (once(x_began)) sig(x_began);
    await(y_seen);
  }
  if (j->signals && atomic_exchange(&j->signalled_body, 1) == 0) {
    sig(body_began);
    usleep(50000);
    sig(body_done);
  }
}

static void tally_init(tally *j, int64_t chunks) {
  *j = (tally){.total = chunks,
               .chunks = chunks,
               .holder = -1,
               .hold_for = caller_waiting,
               .awaited = -1};
}

static void run_tally(int threads, tally *j) {
  rig_pool_run(threads, j->total, j->chunks, body, j);
}

static void run_blocking(int threads, tally *j) {
  rig_pool_run_blocking(threads, j->total, j->chunks, body, j);
}

/* The chunks of [j] that did not run once, and those that ran on a worker
   at or past [threads]. */
static int not_once(const tally *j) {
  int n = 0;
  for (int64_t i = 0; i < j->chunks; i++) n += j->runs[i] != 1;
  return n;
}

static int off(const tally *j, int threads) {
  int n = 0;
  for (int64_t i = 0; i < j->chunks; i++) n += j->on[i] >= threads;
  return n;
}

static int on_worker(const tally *j, int w) {
  int n = 0;
  for (int64_t i = 0; i < j->chunks; i++) n += j->on[i] == w;
  return n;
}

/* A job of one chunk per thread, each waiting until every thread holds
   one: each worker records its thread. Once, before the first scenario. */
static _Atomic int arrived;

static void map_body(int64_t lo, int64_t hi, int w, void *ctx) {
  (void)lo;
  (void)hi;
  int threads = *(int *)ctx;
  if (w < max_mapped) worker_threads[w] = pthread_self();
  atomic_fetch_add(&arrived, 1);
  while (atomic_load(&arrived) < threads && !past()) sched_yield();
}

static void map_workers(void) {
  if (atomic_load(&mapped) > 0) return;
  int threads = rig_pool_threads();
  rig_pool_run(threads, threads, threads, map_body, &threads);
  atomic_store(&mapped, threads < max_mapped ? threads : max_mapped);
}

/* Every thread runs a job, then idles: a worker parks within its window. */
static void kick(void) {
  int t = rig_pool_cores();
  tally j;
  tally_init(&j, max_chunks);
  run_tally(t, &j);
}

static void settle(void) {
  atomic_store(&current, none);
  for (int k = 0; k < 20; k++) kick();
}

/* Starts a scenario: sets its deadline, which every wait from here reads,
   maps the workers and settles the pool, then clears what the last scenario
   left and makes [ph] current. */
static void begin(phase ph) {
  atomic_store(&deadline, now_ns() + patience());
  map_workers();
  settle();
  for (int e = 0; e < events; e++) {
    atomic_store(&signalled[e], 0);
    atomic_store(&order[e], 0);
    atomic_store(&once_flags[e], 0);
  }
  atomic_store(&order_next, 0);
  atomic_store(&timed_out, -1);
  atomic_store(&entered, 0);
  atomic_store(&go, 0);
  atomic_store(&armed, 0);
  atomic_store(&gated, 0);
  atomic_store(&current, ph);
}

/* After a job returned, its round begun: 1 once the [workers], a bit each,
   sleep in waits they began within the round, 0 once one of them is parked
   in a wait begun before it [grace] ns after the call, -1 past the deadline.
   The parked bits are read under the parking mutex (rig_pool_parked): a
   worker holds it from setting its bit until it waits, its mark of the round
   made, so the marks read after them include every one a parked worker
   made. A worker the job woke keeps its bit until it runs, so it looks
   parked in a wait begun before the round until the host schedules it:
   [grace] gives it that time. */
static int asleep_since_return(uint64_t workers, int64_t grace) {
  int64_t until = now_ns() + grace;
  for (;;) {
    uint64_t parked = rig_pool_parked() & workers;
    uint64_t after = atomic_load(&sleeps) & workers;
    if (after == workers && parked == workers) return 1;
    if (past()) return -1;
    if ((parked & ~after) && now_ns() > until) return 0;
    sched_yield();
  }
}

/* The first grace of await_asleep, which doubles at each kick: a kick wakes
   every parked worker, so a grace shorter than the host's wakeups would
   kick forever. */
static const int64_t first_grace_ns = 1000000;

/* A job on every core whose caller's first chunk begins a round, and whose
   workers' chunks wait until it has. */
static void kick_round(void) {
  tally j;
  tally_init(&j, max_chunks);
  j.opens_round = 1;
  run_tally(rig_pool_cores(), &j);
}

/* Runs jobs on every core until the [workers], a bit each, sleep, each in a
   wait it began after a job's caller began its chunks, with no wakeup
   pending. A parked bit alone does not say so: a worker the job signalled
   keeps its bit until it runs. Nor does a wait begun after the job's
   publication: the job signals its parked workers outside the parking mutex
   (wake_parked), so a worker that was parking as the job read its bit can
   run the job and park again before the signal goes out, which then wakes
   that later wait. A job's caller sends every signal before it claims, so a
   wait begun after its first chunk holds none, and no job runs after it:
   such a worker whose bit is set while this thread holds the parking mutex
   waits, and only for a later job. A worker found asleep in a wait begun
   before may hold a signal: another job wakes it, and it parks after that
   job. The round begins there (kick_round), and the workers' chunks wait for
   it, so a worker that runs a chunk parks within the round. One that runs
   none finds the job closed, or its own strip taken, which before the round
   only the caller takes, after its first chunk. Without the wait, a worker
   could run every chunk and park while the caller waited to run again, as
   where the system runs a woken thread on its waker's core and the other
   cores are busy: then at every job. The scenario's phase is set aside
   meanwhile, so none of its hooks acts. Past the deadline, records [asleep]
   as [await] does. */
static void await_asleep(uint64_t workers) {
  int ph = atomic_load(&current);
  atomic_store(&current, falling_asleep);
  int r = 0;
  for (int64_t grace = first_grace_ns; r == 0; grace *= 2) {
    kick_round();
    r = asleep_since_return(workers, grace);
  }
  if (r < 0) gave_up(asleep);
  atomic_store(&current, ph);
}

/* Makes the target park once more with its hook for [e] armed, then waits
   for [e]. The target parks a spin window after it leaves a job, which can
   be before that job returns to its caller: an arm set once the job returned
   could miss the park, and the target would sleep unarmed. So the target
   waits at the gate from its decision to park until the arm is set. It is
   asleep before the kick with no wakeup pending, so the park the gate holds
   is the one after it. */
static void await_park(event e) {
  await_asleep((uint64_t)1 << atomic_load(&target));
  atomic_store(&gated, 1);
  kick();
  atomic_store(&armed, 1);
  atomic_store(&gated, 0);
  await(e);
}

/* Answers */

/* (timed out, values): [timed out] names the event a wait gave up on, ""
   when the timeline held. */
static value answer(const int *v, int n) {
  CAMLparam0();
  CAMLlocal3(r, why, values);
  int e = atomic_load(&timed_out);
  why = caml_copy_string(e < 0 ? "" : event_names[e]);
  values = caml_alloc(n, 0);
  for (int i = 0; i < n; i++) Store_field(values, i, Val_int(v[i]));
  r = caml_alloc_tuple(2);
  Store_field(r, 0, why);
  Store_field(r, 1, values);
  CAMLreturn(r);
}

/* Each scenario releases the runtime: it blocks on the pool's threads. */

/* An add that finds the job closed counts in the next job.
   1. The caller opens N (t = 2, two chunks) and claims both.
   2. W1 sees N and loads inside: open. Holds.
   3. The caller closes N; nothing was inside, so it returns.
   4. W1 adds: it reads closed, and the add counts. Holds.
   5. The caller opens N+1 by clearing closed alone: inside = 1. It claims
      every chunk, closes, reads 1 and waits.
   6. W1 undoes its add: inside = closed. The caller returns.
   Answers: N+1's count at its close, whether closed was set then, whether
   the undo began before N+1 returned, whether inside was closed after, the
   chunks of N and N+1 not run once, those of N+1 off worker 0, whether W1
   entered either job. */
value rig_pool_test_stale_add(value unit) {
  (void)unit;
  int v[8] = {0};
  caml_enter_blocking_section();
  begin(stale_first);
  target = 1;
  tally n, n1;
  tally_init(&n, 2);
  tally_init(&n1, 4);
  atomic_store(&go, 1);
  run_tally(2, &n);
  sig(n_returned);
  await(w_added);
  atomic_store(&current, stale_next);
  run_tally(2, &n1);
  sig(n1_returned);
  v[0] = (int)(inside_at_close & ~RIG_POOL_CLOSED);
  v[1] = (inside_at_close & RIG_POOL_CLOSED) != 0;
  v[2] = order[w_undoing] > 0 && order[w_undoing] < order[n1_returned];
  v[3] = rig_pool_inside() == RIG_POOL_CLOSED;
  v[4] = not_once(&n);
  v[5] = not_once(&n1);
  v[6] = off(&n1, 1);
  v[7] = atomic_load(&entered);
  settle();
  caml_leave_blocking_section();
  return answer(v, 8);
}

/* A worker that saw N enters N+1 before N+1 is published.
   1. The caller opens N (t = 3, three chunks) and claims them.
   2. W sees N and loads inside: open. Holds.
   3. The caller closes N and returns, then opens N+1 (t = 2, 8 chunks) and
      holds before its generation is stored.
   4. W adds: N+1 is open, so W is inside N+1, whose threads it reads. W1
      claims every chunk; W2 claims none. W leaves.
   5. The caller publishes, claims what is left, closes and returns.
   Answers: whether W entered N+1, the chunks of N and N+1 not run once,
   those of N+1 off workers 0 and 1, those of N+1 on W. */
value rig_pool_test_late_entry(value v_worker) {
  int w = Int_val(v_worker);
  int v[5] = {0};
  caml_enter_blocking_section();
  begin(late_first);
  target = w;
  tally n, n1;
  tally_init(&n, 3);
  tally_init(&n1, 8);
  atomic_store(&go, 1);
  run_tally(3, &n);
  atomic_store(&current, late_next);
  run_tally(2, &n1);
  v[0] = atomic_load(&signalled[w_entered]);
  v[1] = not_once(&n);
  v[2] = not_once(&n1);
  v[3] = off(&n1, 2);
  v[4] = on_worker(&n1, w);
  settle();
  caml_leave_blocking_section();
  return answer(v, 5);
}

/* The caller sleeps on done; the last worker out wakes it. W1's chunk
   lasts until the caller set waiting, the caller's waits for W1's claim;
   the caller closes, spins out its window and sleeps; W1 leaves, sees
   waiting and signals. W1's leave counts once it claimed: a leave of the
   settling job may land after it returned. Held: the
   caller holds between setting waiting and reading inside until W1's leave
   landed, so it reads closed and never sleeps, and W1's signal finds no
   sleeper. Answers: whether the caller set waiting, whether W1 left while it
   held (held only), the chunks not run once. */
value rig_pool_test_caller_sleeps(value v_held) {
  int held = Bool_val(v_held);
  int v[3] = {0};
  caml_enter_blocking_section();
  begin(held ? caller_held : caller_sleep);
  tally j;
  tally_init(&j, 2);
  j.holder = 1;
  j.awaited = 1;
  atomic_store(&go, 1);
  run_tally(2, &j);
  int n = 0;
  v[n++] = atomic_load(&signalled[caller_waiting]);
  if (held) v[n++] = order[w_subbed] > order[caller_waiting];
  v[n++] = not_once(&j);
  settle();
  caml_leave_blocking_section();
  return answer(v, n);
}

/* A parked worker and a publication, in three orders, the constructors of
   rig_pool_hooked_probe.mli's wake_order.
   0: W1 sets its parked bit and holds, with the parking mutex, until the
      caller stored the generation; it reads the new one and does not sleep.
   1: W1 decides to park and holds; the caller stores the generation and
      holds until W1 set its bit; W1 reads the new generation.
   2: W1 sleeps in a wait begun after a job returned; the caller sees its
      bit and signals it.
   Answers: whether W1 ran a chunk of the job (the other chunk waits for it
   until the deadline), the chunks not run once. */
value rig_pool_test_wake(value v_order) {
  int which = Int_val(v_order);
  int v[2] = {0};
  caml_enter_blocking_section();
  begin(which == 0 ? wake_bit : which == 1 ? wake_decided : none);
  target = 1;
  if (which == 2)
    await_asleep((uint64_t)1 << target);
  else
    await_park(which == 1 ? w_decided : w_bit);
  tally j;
  tally_init(&j, 2);
  j.awaited = 1;
  atomic_store(&go, 1);
  run_tally(2, &j);
  v[0] = atomic_load(&j.worked[1]);
  v[1] = not_once(&j);
  settle();
  caml_leave_blocking_section();
  return answer(v, 2);
}

/* Narrow jobs (t = 2) leave W2 out past its window: it parks while they
   run. A job on every core opens the burst, so W2 parks once the scenario
   watches; a W2 that parked before would sleep through every narrow job.
   A wide job (t = 3) then needs it. Answers: whether W2 parked during
   the burst, whether it ran a chunk of the wide job, the chunks of the
   narrow jobs and of the wide one not run once. */
value rig_pool_test_narrow_burst(value unit) {
  (void)unit;
  int v[4] = {0};
  caml_enter_blocking_section();
  begin(narrow);
  target = 2;
  kick();
  while (!atomic_load(&signalled[w_bit]) && !past()) {
    tally j;
    tally_init(&j, 2);
    run_tally(2, &j);
    v[2] += not_once(&j);
  }
  atomic_store(&current, none);
  tally wide;
  tally_init(&wide, 3);
  wide.awaited = 2;
  run_tally(3, &wide);
  v[0] = atomic_load(&signalled[w_bit]);
  v[1] = atomic_load(&wide.worked[2]);
  v[3] = not_once(&wide);
  settle();
  caml_leave_blocking_section();
  return answer(v, 4);
}

/* A job wakes only its own workers. W1 and W2 sleep, no wakeup pending; a
   job of two threads, whose caller's chunk waits for W1's, wakes W1. W2
   sleeps on: woken for a job it takes no part in, it would park again at
   once, so nothing is held for and the test samples 20 ms after the job's
   end. Answers: whether
   W1 ran a chunk, whether W2 parked again, the chunks not run once. */
value rig_pool_test_narrow_wake(value unit) {
  (void)unit;
  int v[3] = {0};
  caml_enter_blocking_section();
  begin(none);
  await_asleep((uint64_t)1 << 1 | (uint64_t)1 << 2);
  atomic_store(&current, narrow_wake);
  tally j;
  tally_init(&j, 2);
  j.awaited = 1;
  run_tally(2, &j);
  v[0] = atomic_load(&j.worked[1]);
  v[1] = await_until(w2_parking, now_ns() + 20000000);
  v[2] = not_once(&j);
  settle();
  caml_leave_blocking_section();
  return answer(v, 3);
}

/* A caller whose claims find no chunk sleeps at once in a blocking job, and
   spins first in a compute job.
   1. The caller opens a job (t = 2, two chunks) and claims chunk 0, whose
      call waits until W1 ran chunk 1.
   2. W1's chunk 1 lasts until the caller closed the job.
   3. The caller closes the job, W1 being inside, and holds until W1 left.
   4. A blocking job's caller sets waiting, reads W1 gone and returns. A
      compute job's caller spins, reads W1 gone and returns, never waiting.
   Answers: whether the caller set waiting, the chunks not run once. */
value rig_pool_test_caller_closes(value v_blocking) {
  int blocking = Bool_val(v_blocking);
  int v[2] = {0};
  caml_enter_blocking_section();
  begin(caller_closes);
  tally j;
  tally_init(&j, 2);
  j.holder = 1;
  j.hold_for = j_closed;
  j.awaited = 1;
  the_caller = pthread_self();
  atomic_store(&go, 1);
  if (blocking)
    run_blocking(2, &j);
  else
    run_tally(2, &j);
  v[0] = atomic_load(&signalled[caller_waiting]);
  v[1] = not_once(&j);
  settle();
  caml_leave_blocking_section();
  return answer(v, 2);
}

/* A blocking job's worker that finds no chunk left parks at once: between
   its leave and its decision to park it only reads the clock and the
   generation, where a compute worker spins (rig_pool.c's spin_ns). Each of
   [park_runs] blocking jobs of two threads, whose caller's chunk waits for
   the worker's, times the two points; the least time leaves out jobs in
   which the system took the worker off its core between them. Answers: that
   least, in ns. */
enum { park_runs = 7 };

value rig_pool_test_worker_parks(value unit) {
  (void)unit;
  int64_t least = INT64_MAX;
  caml_enter_blocking_section();
  begin(worker_parks);
  atomic_store(&go, 1);
  for (int k = 0; k < park_runs; k++) {
    atomic_store(&left_at, 0);
    atomic_store(&signalled[w_parked], 0);
    tally j;
    tally_init(&j, 2);
    j.awaited = 1;
    run_blocking(2, &j);
    await(w_parked);
    int64_t took = atomic_load(&parked_at) - atomic_load(&left_at);
    if (took < least) least = took;
  }
  settle();
  caml_leave_blocking_section();
  int v[1] = {least > INT32_MAX ? INT32_MAX : (int)least};
  return answer(v, 1);
}

static void *runner(void *ctx) {
  tally *j = ctx;
  run_tally(2, j);
  return NULL;
}

/* The chunks of [j] run, counted once per call. */
static int ran(const tally *j) {
  int n = 0;
  for (int64_t i = 0; i < j->chunks; i++) n += j->runs[i];
  return n;
}

static void *taker(void *ctx) {
  taker_thread = pthread_self();
  atomic_store(&taker_known, 1);
  run_tally(2, ctx);
  return NULL;
}

/* A compute job waits for another thread's to end.
   1. Thread X runs a job (t = 2, two chunks) whose chunks hold.
   2. Once one began, thread Y begins a job (t = 2, four chunks). It finds
      the pool taken and signals before it waits.
   3. The caller waits until Y signalled, or a chunk of Y's job ran, reads
      the chunks of Y's job that ran, and lets X's chunks go on.
   Answers: whether Y found the pool taken, the chunks of Y's job run by then,
   the chunks of X's and Y's jobs not run once. */
value rig_pool_test_take_waits(value unit) {
  (void)unit;
  int v[4] = {0};
  caml_enter_blocking_section();
  begin(take_wait);
  atomic_store(&taker_known, 0);
  tally x, y;
  tally_init(&x, 2);
  x.holds = 1;
  tally_init(&y, 4);
  atomic_store(&go, 1);
  pthread_t xt, yt;
  int x_made = pthread_create(&xt, NULL, runner, &x) == 0;
  if (x_made) await(x_began);
  int y_made = x_made && pthread_create(&yt, NULL, taker, &y) == 0;
  if (y_made) {
    while (!atomic_load(&signalled[y_taking]) && ran(&y) == 0 && !past())
      sched_yield();
    v[0] = atomic_load(&signalled[y_taking]);
    if (!v[0] && ran(&y) == 0) gave_up(y_taking);
  }
  v[1] = ran(&y);
  sig(y_seen);
  if (x_made) pthread_join(xt, NULL);
  if (y_made) pthread_join(yt, NULL);
  v[2] = not_once(&x);
  v[3] = not_once(&y);
  settle();
  caml_leave_blocking_section();
  return answer(v, 4);
}

/* A child made by fork runs a job on every core; it exits with the chunks
   not run once. */
static int fork_child(void) {
  pid_t pid = fork();
  if (pid == 0) {
    atomic_store(&current, none);
    tally j;
    tally_init(&j, max_chunks);
    run_tally(rig_pool_cores(), &j);
    _exit(not_once(&j));
  }
  return pid;
}

/* The child's exit code, or 256 plus the signal that ended it: SIGKILL once
   it has not exited a quarter of [patience] past the deadline, which ends a
   child whose job hangs. The child's own waits end at the deadline, so a
   child that gives up still answers first. -1 if there is no child to wait
   for. */
static int child_status(pid_t pid) {
  if (pid < 0) return -1;
  int64_t last = atomic_load(&deadline) + patience() / 4;
  int status;
  pid_t r;
  while ((r = waitpid(pid, &status, WNOHANG)) == 0 && now_ns() <= last) {
    struct timespec ms = {0, 1000000};
    nanosleep(&ms, NULL);
  }
  if (r == 0) {
    kill(pid, SIGKILL);
    while ((r = waitpid(pid, &status, 0)) < 0 && errno == EINTR) {
    }
  }
  if (r != pid) return -1;
  return WIFEXITED(status) ? WEXITSTATUS(status) : 256 + WTERMSIG(status);
}

/* Fork while W1 holds the parking mutex: the child builds its own pool.
   Answers: the child's exit status. */
value rig_pool_test_fork_parked(value unit) {
  (void)unit;
  int v[1] = {0};
  caml_enter_blocking_section();
  begin(fork_parked);
  target = 1;
  await_park(w_bit);
  pid_t pid = fork_child();
  sig(forked);
  v[0] = child_status(pid);
  settle();
  caml_leave_blocking_section();
  return answer(v, 1);
}

/* Fork from a thread while another thread's job of two threads runs a
   body of 50 ms. Answers: whether fork returned after the body ended, the
   child's exit status. */
value rig_pool_test_fork_running(value unit) {
  (void)unit;
  int v[2] = {0};
  caml_enter_blocking_section();
  begin(none);
  tally j;
  tally_init(&j, 4);
  j.signals = 1;
  pthread_t thread;
  int made = pthread_create(&thread, NULL, runner, &j) == 0;
  if (made) await(body_began);
  pid_t pid = fork_child();
  v[0] = atomic_load(&signalled[body_done]);
  if (made) pthread_join(thread, NULL);
  v[1] = child_status(pid);
  settle();
  caml_leave_blocking_section();
  return answer(v, 2);
}

/* A child made by fork, whose pool is not made yet, runs a job on every core
   with the first, second, then third of the pool's callocs refused, then one
   with none refused, whose chunks wait for worker 1. It exits with 1 if a
   refused job made fewer callocs than its refusal's, left a chunk not run
   once or ran one on a worker, plus 2 if worker 1 ran no chunk once the
   pool was made. Answers: the child's exit status. */
value rig_pool_test_unmade(value unit) {
  (void)unit;
  int v[1] = {0};
  caml_enter_blocking_section();
  begin(none);
  pid_t pid = fork();
  if (pid == 0) {
    atomic_store(&current, none);
    int failed = 0;
    for (int k = 1; k <= 3; k++) {
      atomic_store(&refused, k);
      tally j;
      tally_init(&j, max_chunks);
      run_tally(rig_pool_cores(), &j);
      failed |=
          atomic_load(&refused) != 0 || not_once(&j) > 0 || off(&j, 1) > 0;
    }
    atomic_store(&refused, 0);
    tally made;
    tally_init(&made, max_chunks);
    made.awaited = 1;
    run_tally(rig_pool_cores(), &made);
    _exit(failed | (atomic_load(&made.worked[1]) ? 0 : 2));
  }
  v[0] = child_status(pid);
  caml_leave_blocking_section();
  return answer(v, 1);
}

/* The first call of rig_pool_performance_cores in a process that has not
   made one: thread A holds where it rated the CPUs, before it publishes the
   count. This thread forks there: the child reads the performance cores and
   runs a job on every core, as fork_child does. A is then released.
   Answers: the child's exit status. */
static void *first_counter(void *arg) {
  (void)arg;
  rig_pool_performance_cores();
  return NULL;
}

value rig_pool_test_first_cores(value unit) {
  (void)unit;
  int v[1] = {0};
  caml_enter_blocking_section();
  atomic_store(&deadline, now_ns() + patience());
  atomic_store(&first_hold, 1);
  atomic_store(&current, first_counting);
  pthread_t a;
  int made = pthread_create(&a, NULL, first_counter, NULL) == 0;
  if (made) await(first_held);
  pid_t pid = fork();
  if (pid == 0) {
    atomic_store(&current, none);
    rig_pool_performance_cores();
    tally j;
    tally_init(&j, max_chunks);
    run_tally(rig_pool_cores(), &j);
    _exit(not_once(&j));
  }
  sig(forked);
  v[0] = child_status(pid);
  if (made) pthread_join(a, NULL);
  atomic_store(&current, none);
  caml_leave_blocking_section();
  return answer(v, 1);
}

/* Waits within a job */

/* A job of two chunks on two threads. Each chunk first waits until both
   are claimed, so the caller, which claims chunk 0 first, leaves chunk 1
   to worker 1. Chunk 0 then waits until [word] is 1; chunk 1 waits for
   [before], then stores 1 and wakes, then signals l_stored. So the waiter and the waker are two calls of one job, the
   waker's work claimed before the wait, as rig_pool.h asks. */
typedef struct {
  int64_t word;
  event before;
  _Atomic int ran[2];
  _Atomic int arrived;
} lot_job;

static void lot_body(int64_t lo, int64_t hi, int w, void *ctx) {
  (void)w;
  lot_job *j = ctx;
  for (int64_t i = lo; i < hi; i++) {
    atomic_fetch_add(&j->ran[i], 1);
    atomic_fetch_add(&j->arrived, 1);
    while (atomic_load(&j->arrived) < 2 && !past()) sched_yield();
    if (i == 0) {
      rig_pool_wait(&j->word, 1);
      continue;
    }
    await(j->before);
    __atomic_store_n(&j->word, 1, __ATOMIC_SEQ_CST);
    rig_pool_wake();
    sig(l_stored);
  }
}

static int lot_not_once(const lot_job *j) {
  return (atomic_load(&j->ran[0]) != 1) + (atomic_load(&j->ran[1]) != 1);
}

/* Waiter W, the caller, and waker K, worker 1:
   1. W's spin ends unmet; it counts itself a sleeper, then holds.
   2. K stores 1 and reads a sleeper, before it takes the mutex W holds.
   3. W reads its word again: 1. It returns without sleeping; K's
      broadcast wakes no one.
   Answers: whether K read a sleeper, the chunks not run once. */
static void lot_counted(int *v) {
  begin(lot_counted_first);
  lot_job j = {.before = l_counted};
  rig_pool_run(2, 2, 2, lot_body, &j);
  v[0] = atomic_load(&signalled[l_read]);
  v[1] = lot_not_once(&j);
  settle();
}

/* Waiter W, the caller, and waker K, worker 1:
   1. W's spin ends unmet; it holds before it takes the mutex.
   2. K stores 1 and wakes, reading no sleeper, and signals.
   3. W counts itself a sleeper and reads its word again: 1. It returns.
   Answers: whether K's wake returned before W counted itself, the chunks
   not run once. */
static void lot_store(int *v) {
  begin(lot_store_first);
  lot_job j = {.before = l_parking};
  rig_pool_run(2, 2, 2, lot_body, &j);
  v[0] = atomic_load(&order[l_stored]) < atomic_load(&order[l_counted]);
  v[1] = lot_not_once(&j);
  settle();
}

value rig_pool_test_lot_wake(value v_counted_first) {
  int counted_first = Bool_val(v_counted_first);
  int v[2] = {0};
  caml_enter_blocking_section();
  if (counted_first)
    lot_counted(v);
  else
    lot_store(v);
  caml_leave_blocking_section();
  return answer(v, 2);
}

static void *lot_runner(void *ctx) {
  rig_pool_run(2, 2, 2, lot_body, ctx);
  return NULL;
}

static void *outsider(void *ctx) {
  (void)ctx;
  outsider_thread = pthread_self();
  atomic_store(&outsider_known, 1);
  rig_pool_wake();
  return NULL;
}

/* Fork while a thread outside any job holds the sleepers' mutex:
   1. Thread X runs a job whose waiter W, X itself, counts itself a sleeper
      and sleeps; its waker K, worker 1, waits.
   2. Thread Y wakes, reads W among the sleepers, and holds.
   3. K stores 1 and wakes W; X's job ends.
   4. Y takes the sleepers' mutex and holds it.
   5. This thread forks. The child runs a job whose waker waits until its
      waiter counted itself a sleeper, then stores and wakes it. It exits
      with the chunks not run once, plus 4 if the waiter did not count
      itself.
   Answers: the child's exit status. */
value rig_pool_test_fork_lot(value unit) {
  (void)unit;
  int v[1] = {0};
  caml_enter_blocking_section();
  begin(lot_fork);
  atomic_store(&outsider_known, 0);
  lot_job x = {.before = y_read};
  pthread_t xt, yt;
  int x_made = pthread_create(&xt, NULL, lot_runner, &x) == 0;
  if (x_made) await(l_counted);
  int y_made = x_made && pthread_create(&yt, NULL, outsider, NULL) == 0;
  if (x_made) pthread_join(xt, NULL);
  sig(j_done);
  if (y_made) await(y_holding);
  pid_t pid = fork();
  if (pid == 0) {
    atomic_store(&outsider_known, 0);
    atomic_store(&signalled[l_counted], 0);
    atomic_store(&once_flags[l_counted], 0);
    lot_job c = {.before = l_counted};
    rig_pool_run(2, 2, 2, lot_body, &c);
    _exit(lot_not_once(&c) + (atomic_load(&signalled[l_counted]) ? 0 : 4));
  }
  sig(forked);
  v[0] = child_status(pid);
  if (y_made) pthread_join(yt, NULL);
  settle();
  caml_leave_blocking_section();
  return answer(v, 1);
}
