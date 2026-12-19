/*---------------------------------------------------------------------------
   Copyright (c) 2026 The Raven authors. All rights reserved.
   SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*/

/* Jobs: on how many threads a piece of work runs, and the scratch its
   threads keep.

   A job's threads follow from its cost (cpu.h, Calls and jobs), its share
   of its call's: as many as save more time than they add, a thread more
   while cost/t - cost/(t + 1) is at least NX_CPU_THREAD_BYTES, what each
   thread adds with the workers awake, and one where those threads and the
   job's start, NX_CPU_START_BYTES, take longer than one thread: a call
   pays the start for each of its jobs. On the 26 calls it was measured
   over, products, maps, reductions and casts of 0.6 to 50 us on one core
   of mochi run back to back at 1 to 6 threads (cpu.h), the threads this
   gives took on average 1.02 times the best count's time, at most 1.24 (a
   cast to float16 that costs 4 times its time), where one thread per 2 us
   of cost took 1.18, at most 2.08 (a 50^3 float32 product). Work whose
   threads take longer to start, as the M1's matrix unit's do, states what
   its threads add (nx_cpu_job_at). The threads are the performance cores
   while the bytes the job touches fit in the caches, and every core past
   NX_CPU_CACHE_BYTES: a job the caches hold ran up to 1.6 times as long on
   all ten of the M1 Max's cores as on its eight performance cores, and
   past the caches the efficiency cores add their share of the memory's
   bandwidth (a 64 MiB copy: 665 us on ten, 789 on eight).

   A job never releases the domain lock: the call it runs in releases it
   for its whole work at its entry, or holds it through work that costs
   less than NX_CPU_RELEASE_BYTES. A held call runs its jobs on the
   calling thread alone, and only a released call's jobs use the pool: the
   pool runs one job on several threads at a time, so a thread that held
   the lock while it waited for another domain's job would keep every
   domain's collections waiting as long. The flag is nx.cpu's own: rig
   runs its jobs on rig_pool directly, and the engine reaches nx.cpu
   through its externals, each of which sets the flag at its entry and
   clears it at its exit. A body may begin a job of its own, as a
   factorisation's GEMM updates do. */

#include <stdlib.h>

#include "cpu.h"

_Thread_local int nx_cpu_held;
_Thread_local int nx_cpu_one;

/* The calling thread's count of tables nx_cpu_alloc_released allocated. */
static _Thread_local long released_tables;

void *nx_cpu_alloc_released(size_t n) {
  void *p = nx_alloc_released(n);
  if (p != NULL) released_tables++;
  return p;
}

value nx_cpu_released_tables(value unit) {
  (void)unit;
  return Val_long(released_tables);
}

/* Sets nx_cpu_one to [v] and answers its value before: one_thread's
   scope. */
value nx_cpu_one_thread(value v) {
  value was = Val_bool(nx_cpu_one);
  nx_cpu_one = Bool_val(v);
  return was;
}

int nx_cpu_threads(int64_t bytes, double cost) {
  return nx_cpu_threads_at(bytes, cost, NX_CPU_THREAD_BYTES);
}

int nx_cpu_threads_at(int64_t bytes, double cost, double thread_bytes) {
  if (nx_cpu_held || nx_cpu_one) return 1;
  int cores = bytes > NX_CPU_CACHE_BYTES ? rig_pool_cores()
                                         : rig_pool_performance_cores();
  int threads = 1;
  while (threads < cores && cost >= thread_bytes * threads * (threads + 1))
    threads++;
  double spread = cost / threads + NX_CPU_START_BYTES +
                  thread_bytes * (threads - 1);
  return spread < cost ? threads : 1;
}

/* Runs [body] over [0, total) in [chunks] chunks on at most [threads]. */
static void run(int64_t total, int threads, int64_t chunks,
                rig_pool_body body, void *ctx) {
  if (total <= 0) return;
  if (threads > total) threads = (int)total;
  if (threads <= 1) body(0, total, 0, ctx);
  else rig_pool_run(threads, total, chunks, body, ctx);
}

void nx_cpu_job(int64_t total, int64_t bytes, double cost, rig_pool_body body,
                void *ctx) {
  int threads = nx_cpu_threads(bytes, cost);
  run(total, threads, (int64_t)threads * NX_CPU_CHUNKS, body, ctx);
}

/* A job of blocks takes up to BLOCKS a core. A job of one block a thread
   runs as long as its slowest core's block: on mochi, whose efficiency cores
   number a hash table's rows at a third of its performance cores' speed
   under load, a million rows' float32 sort took 1.37 ms in 14 blocks and
   1.12 in 28, unique of 10K keys 2.29 and 2.01. At 4 a core a block's own
   work, a table over its keys, outgrew the gain: unique of 1000 float16
   keys took 0.35, 0.36 and 0.41 ms (load 5.5, 2026-12-20). Below load 4
   the sort took 0.96-0.99 ms in 28 blocks against 0.94-0.95 in 14; from 4
   to 5.4, 1.12-1.17 against 1.36-1.43. */
#define BLOCKS 2

int64_t nx_cpu_blocks(int64_t n, int64_t least) {
  int64_t most = (int64_t)BLOCKS * rig_pool_cores();
  int64_t b = n / (least > 0 ? least : 1);
  return b < 1 ? 1 : b > most ? most : b;
}

/* A long job takes a chunk per CHUNK_BYTES of cost, 8 us on mochi, or per
   CHUNK_STARTS times what a thread adds to it where that is more (the M1's
   matrix unit), so that its end waits for a short one. On mochi, a Core
   Ultra 5 235, whose efficiency cores run a product at 0.6 of its
   performance cores' speed, the threads of a 1024^3 float32 product idled
   12% of the time on 4 chunks a thread and 3% on many. With chunks twice
   as long a 512^3 one took 205 us against 193, though a 500 x 500 x 33
   float64 one, short for so many chunks, 24 against 26. */
#define CHUNK_BYTES (512 * 1024)
#define CHUNK_STARTS 4

int64_t nx_cpu_chunks_at(int64_t bytes, double cost, double thread_bytes,
                         int least) {
  int threads = nx_cpu_threads_at(bytes, cost, thread_bytes);
  double chunk = CHUNK_STARTS * thread_bytes;
  int64_t chunks =
      (int64_t)(cost / (chunk > CHUNK_BYTES ? chunk : CHUNK_BYTES));
  int64_t floor = (int64_t)threads * least;
  return threads <= 1 ? 1 : chunks < floor ? floor : chunks;
}

void nx_cpu_job_at(int64_t total, int64_t bytes, double cost,
                   double thread_bytes, rig_pool_body body, void *ctx) {
  int threads = nx_cpu_threads_at(bytes, cost, thread_bytes);
  run(total, threads,
      nx_cpu_chunks_at(bytes, cost, thread_bytes, NX_CPU_CHUNKS), body, ctx);
}

/* Scratch

   Each thread keeps KEPT buffers from call to call, each up to KEPT_BYTES:
   an allocation past 32 KiB goes to the system and back, 0.7 us on the
   M1, as long as packing a 128^3 product takes, and keeping the
   transforms' buffers saved 0.13 to 0.23 us a call of 64 to 1024 points
   (fft.c). KEPT is the most a kernel holds at once on one thread: eight
   for a complex product whose result is of another dtype than its sums
   and whose contracted runs are several (gemm_complex.c, gemm_rounded.c,
   gemm_runs.c), its sums R, a's and b's runs copied into C order, a's
   and the init's parts and b's blocks, and on worker 0 the packed b and
   its tile; five for a Moments scan of an
   aliased operand (reduce.c), four for a transform (fft.c). A Reduce of
   several reductions holds two carrier copies for each at once, and the
   terms they share (reduce.c, run_all), so those past KEPT are fresh,
   freed when given back. A
   thread also keeps one spare block (nx_cpu_spare), and its buffers and
   spare are freed when it ends. */
#define KEPT 8
#define KEPT_BYTES (4 * 1024 * 1024)
#define ALIGN 128

typedef struct {
  void *p;
  int64_t n;
  int held;
} buffer;

typedef struct {
  buffer b[KEPT];
  void *spare;
} kept;

/* A thread's kept is made at its first use, and kept_drop frees it as the
   thread ends (rig_pool_at_thread_exit). */
static _Thread_local kept *kept_here;

static void kept_drop(void *v) {
  kept *k = v;
  for (int i = 0; i < KEPT; i++) nx_cpu_aligned_free(k->b[i].p);
  free(k->spare);
  free(k);
  kept_here = NULL;
}

/* The calling thread's kept, made at its first use; NULL if it cannot
   be. */
static kept *mine(void) {
  if (kept_here != NULL) return kept_here;
  kept *k = calloc(1, sizeof *k);
  if (k != NULL && rig_pool_at_thread_exit(kept_drop, k))
    return kept_here = k;
  free(k);
  return NULL;
}

void **nx_cpu_spare(void) {
  kept *k = mine();
  return k != NULL ? &k->spare : NULL;
}

static void *fresh(int64_t bytes) {
  int64_t n = bytes > 0 ? (bytes + ALIGN - 1) / ALIGN * ALIGN : ALIGN;
  return nx_cpu_aligned(ALIGN, (size_t)n);
}

/* The first free buffer that fits, else the smallest free one grown, so
   the larger ones stay for the calls that need them. */
void *nx_cpu_take(int64_t bytes) {
  kept *k = bytes > KEPT_BYTES ? NULL : mine();
  if (k == NULL) return fresh(bytes);
  buffer *grow = NULL;
  for (int i = 0; i < KEPT; i++) {
    buffer *b = &k->b[i];
    if (b->held) continue;
    if (b->p != NULL && b->n >= bytes) {
      b->held = 1;
      return b->p;
    }
    if (grow == NULL || b->n < grow->n) grow = b;
  }
  if (grow == NULL) return fresh(bytes);
  nx_cpu_aligned_free(grow->p);
  grow->p = fresh(bytes);
  grow->n = grow->p ? bytes : 0;
  grow->held = grow->p != NULL;
  return grow->p;
}

void nx_cpu_give(void *p) {
  kept *k = kept_here;
  for (int i = 0; k != NULL && i < KEPT; i++)
    if (k->b[i].p == p && k->b[i].held) {
      k->b[i].held = 0;
      return;
    }
  nx_cpu_aligned_free(p);
}
