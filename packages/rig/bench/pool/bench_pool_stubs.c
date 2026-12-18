/*---------------------------------------------------------------------------
   Copyright (c) 2026 The Raven authors. All rights reserved.
   SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*/

/* Jobs for the pool's bench, run through rig_pool.h as a kernel runs them.

   The bench program has one domain, so the stubs keep the runtime during a
   job: releasing it would add its own cost to every row. */

#define _GNU_SOURCE

#include <caml/mlvalues.h>

#include <stdint.h>
#include <stdlib.h>

#include "rig_pool.h"
#include "rig_pool_probe.h"

/* Empty jobs */

static void empty(int64_t lo, int64_t hi, int worker, void *ctx) {
  (void)lo;
  (void)hi;
  (void)worker;
  (void)ctx;
}

/* [empty threads total chunks] runs a job whose bodies do nothing. */
value rig_pool_bench_empty(value v_threads, value v_total, value v_chunks) {
  rig_pool_run(Int_val(v_threads), Long_val(v_total), Long_val(v_chunks), empty,
              NULL);
  return Val_unit;
}

/* [busy gap] keeps the calling thread busy for [gap] nanoseconds, as a
   caller between two jobs. */
value rig_pool_bench_busy(value v_gap) {
  int64_t end = now_ns() + Long_val(v_gap);
  while (now_ns() < end) {
  }
  return Val_unit;
}

/* Compute-bound jobs

   A unit is a chain of dependent multiply-adds, which no core runs faster
   than its latency allows, so a job's time is its slowest thread's share.
   Each worker keeps its result a cache line away from the others'. */

enum { line = 64 };

typedef struct {
  double x;
  char pad[line - sizeof(double)];
} sink;

typedef struct {
  int64_t total, unit_steps;
  int skewed;
  sink *sinks;
} work;

/* The steps of unit [u]: [unit_steps] each when balanced; when skewed, a
   ramp from 2 * unit_steps down to 0, the costliest first, with the same
   sum. */
static int64_t steps(const work *w, int64_t u) {
  if (!w->skewed) return w->unit_steps;
  return 2 * w->unit_steps * (w->total - u) / w->total;
}

static void compute(int64_t lo, int64_t hi, int worker, void *ctx) {
  work *w = ctx;
  double x = w->sinks[worker].x;
  for (int64_t u = lo; u < hi; u++)
    for (int64_t s = steps(w, u); s > 0; s--) x = x * 0.999999 + 1e-9;
  w->sinks[worker].x = x;
}

static sink *sinks(void) {
  static sink *s;
  if (s == NULL) {
    s = calloc((size_t)rig_pool_cores(), sizeof *s);
    if (s == NULL) abort();
  }
  return s;
}

/* [compute threads total chunks unit_steps skewed] runs a compute-bound
   job. */
value rig_pool_bench_compute(value v_threads, value v_total, value v_chunks,
                             value v_unit_steps, value v_skewed) {
  work w = {Long_val(v_total), Long_val(v_unit_steps), Bool_val(v_skewed),
            sinks()};
  rig_pool_run(Int_val(v_threads), w.total, Long_val(v_chunks), compute, &w);
  return Val_unit;
}

/* Memory-bound jobs

   A fill of [fill_floats] floats, 4 MiB, which the cores' caches hold
   between jobs when each core stores the same part every time. */

enum { fill_floats = 1 << 20 };

static float *fill_buffer(void) {
  static float *b;
  if (b == NULL) {
    b = calloc(fill_floats, sizeof *b);
    if (b == NULL) abort();
  }
  return b;
}

static void fill(int64_t lo, int64_t hi, int worker, void *ctx) {
  (void)worker;
  float *b = ctx;
  for (int64_t i = lo; i < hi; i++) b[i] = 1.0f;
}

/* [fill threads chunks] runs the fill on [threads] threads in [chunks]
   chunks. */
value rig_pool_bench_fill(value v_threads, value v_chunks) {
  rig_pool_run(Int_val(v_threads), fill_floats, Long_val(v_chunks), fill,
               fill_buffer());
  return Val_unit;
}
