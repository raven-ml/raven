/*---------------------------------------------------------------------------
   Copyright (c) 2026 The Raven authors. All rights reserved.
   SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*/

/* The two drivers that run linked code, the host's and the software
   device's. */

#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define CAML_NAME_SPACE
#include <caml/alloc.h>
#include <caml/fail.h>
#include <caml/mlvalues.h>

#include "rig.h"
#include "rig_clock.h"
#include "rig_pool.h"
#include "rig_stubs.h"

/* Launches

   Linked code follows System V on x86_64, Windows included, whose own
   convention differs: a function pointer to it carries the attribute,
   which is the default on other systems. */

#if defined(__x86_64__)
#define SYSV __attribute__((sysv_abi))
#else
#define SYSV
#endif

typedef void(SYSV *entry)(const void *, int64_t, int64_t);

/* Loaded code need not have Clang function-type metadata before its entry.
   That probe can read outside the mapping; other sanitizer checks apply. */
#if defined(__clang__)
__attribute__((no_sanitize("function")))
#endif
static inline void invoke(entry f, const void *params, int64_t first,
                          int64_t end) {
  rig_code_sync();
  f(params, first, end);
}

/* The most threads a launch has: past it, a thread's index and the end of a
   range would not fit an int64_t. */
#define MOST_THREADS (UINT64_C(1) << 62)

/* The threads of [b]'s grid, or 0 for a grid with an empty axis or more
   than MOST_THREADS threads. [*groups] is its groups, or 0 where the threads
   are 0. */
static uint64_t threads_of(const struct rig_block *b, uint64_t *groups) {
  uint64_t g = 1, t = 1, n;
  *groups = 0;
  for (int i = 0; i < 3; i++) {
    if (__builtin_mul_overflow(g, (uint64_t)b->groups[i], &g) ||
        __builtin_mul_overflow(t, (uint64_t)b->threads[i], &t))
      return 0;
  }
  if (__builtin_mul_overflow(g, t, &n) || n == 0 || n > MOST_THREADS)
    return 0;
  *groups = g;
  return n;
}

static const struct rig_block *block_of(const struct rig_part *p,
                                        const uint8_t *args) {
  return (const struct rig_block *)(const void *)(args + p->launch.args.block);
}

/* Whether the launch [p] runs: it has no shared memory, over a grid of
   threads that fits threads_of. [*groups] is its groups, which the room check
   leaves in the part's scratch for the submit. */
static int runs(const struct rig_part *p, const uint8_t *args,
                uint64_t *groups) {
  const struct rig_block *b = block_of(p, args);
  return threads_of(b, groups) != 0 && b->shared == 0;
}

/* The host runs launches alone. */
static int host_room(void *self, int nwaits, const struct rig_part *parts,
                     int n, void *scratch, const uint8_t *args) {
  (void)self;
  (void)nwaits;
  uint64_t *groups = scratch;
  for (int i = 0; i < n; i++)
    if (parts[i].kind != RIG_LAUNCH || !runs(&parts[i], args, &groups[i]))
      return RIG_NEVER;
  return RIG_FITS;
}

/* [n] launches that need no order among themselves, a lone launch among them:
   one job of the pool, whose units are their groups laid end to end.
   [before[i]] counts the groups of the launches before [i]. */
struct set {
  const struct rig_part *parts;
  int n;
  const int64_t *before;
  uint8_t *args;
};

/* Runs the groups [lo, hi) of the set [ctx], a call for each launch they are
   of. */
static void run_groups(int64_t lo, int64_t hi, int worker, void *ctx) {
  (void)worker;
  const struct set *s = ctx;
  /* The launch that holds group [lo], and its first group. */
  int i = 0, past = s->n;
  int64_t first = 0;
  while (past - i > 1) {
    int mid = i + (past - i) / 2;
    if (s->before[mid] <= lo) i = mid, first = s->before[mid];
    else past = mid;
  }
  for (; lo < hi; i++) {
    const struct rig_part *p = &s->parts[i];
    const uint32_t *t = block_of(p, s->args)->threads;
    int64_t threads = (int64_t)t[0] * t[1] * t[2], end = hi;
    if (i + 1 < s->n && s->before[i + 1] < hi) end = s->before[i + 1];
    invoke((entry)(uintptr_t)p->launch.code,
           rig_place(&p->launch.args, s->args), (lo - first) * threads,
           (end - first) * threads);
    first = lo = end;
  }
}

/* Runs the set of launches that starts at part [i], and answers the index past
   it. The pool runs a chunk per group on at most a thread per performance
   core, and no more than the set states. Every call of a launch shares one
   copy of its parameters, refs placed, in its block's place. A part's
   [scratch] holds its groups, and then the groups before it in its job. A
   launch whose groups would take a job past MOST_THREADS starts the next. */
static int launch(const struct rig_part *parts, int i, void *scratch,
                  uint8_t *args, const uint64_t *slots) {
  int past = i + 1 + parts[i].more, threads = rig_pool_performance_cores();
  if (parts[i].workers != 0 && parts[i].workers < threads)
    threads = parts[i].workers;
  while (i < past) {
    int64_t *before = (int64_t *)scratch + i, total = 0;
    struct set s = {&parts[i], 0, before, args};
    for (; i < past && before[s.n] <= (int64_t)MOST_THREADS - total; i++) {
      const struct rig_args *a = &parts[i].launch.args;
      rig_params(rig_place(a, args), a, args, slots);
      int64_t groups = before[s.n];
      before[s.n++] = total;
      total += groups;
    }
    rig_pool_run(threads, total, total, run_groups, &s);
  }
  return past;
}

/* The host's state: its driver. Its word is slot 0's. The submitting thread
   runs the launches in order, then makes [v] observable, so every value is
   reached when its submit returns. */
static struct {
  const struct rig_driver *driver;
} host;

static int host_submit(void *self, uint64_t v, const struct rig_wait *waits,
                       int nwaits, const struct rig_part *parts, int nparts,
                       void *scratch, uint8_t *args,
                       const uint64_t *slots, int nslots, uint64_t *times,
                       const char **failure) {
  (void)self;
  (void)waits;
  (void)nwaits;
  (void)nslots;
  (void)failure;
  if (times != NULL) times[0] = rig_now_ns();
  for (int i = 0; i < nparts;)
    i = launch(parts, i, scratch, args, slots);
  if (times != NULL) times[1] = rig_now_ns();
  atomic_store_explicit(rig_words(), v, memory_order_release);
  return RIG_COMMITTED;
}

static const struct rig_driver host_driver = {host_room, host_submit, NULL,
                                              NULL, NULL};

void *rig_host_state(void) {
  host.driver = &host_driver;
  return &host;
}

/* The software device

   A software device's memory is host memory from the C library's aligned
   allocator, and the submitting thread runs its work: its C calls, its
   copies over host addresses and its launches, as the host runs them. Its
   state is its driver and the address of its word, the word rig gave its
   open. */

struct software {
  const struct rig_driver *driver;
  _Atomic uint64_t *word;
};

/* Where [n] bytes of a software device start: on a page from 64 KiB on. */
static size_t software_align(size_t n) {
  return n >= (1 << 16) ? rig_page_bytes() : 64;
}

/* [v_n] bytes of host memory, or 0. */
value caml_rig_software_alloc(value v_n) {
  size_t n = (size_t)Long_val(v_n);
  return Val_long((intnat)rig_aligned_alloc(software_align(n), n));
}

value caml_rig_software_free(value v_p, value v_n) {
  size_t n = (size_t)Long_val(v_n);
  rig_aligned_free((void *)Long_val(v_p), software_align(n), n);
  return Val_unit;
}

/* A software device runs C calls, copies, and the launches the host runs. */
static int software_room(void *self, int nwaits, const struct rig_part *parts,
                         int n, void *scratch, const uint8_t *args) {
  (void)self;
  (void)nwaits;
  uint64_t *groups = scratch;
  for (int i = 0; i < n; i++) {
    const struct rig_part *p = &parts[i];
    if (p->kind == RIG_LAUNCH ? !runs(p, args, &groups[i])
                              : p->kind != RIG_C_CALL && p->kind != RIG_COPY)
      return RIG_NEVER;
  }
  return RIG_FITS;
}

/* Runs the copy part [p] over host addresses: a fill sets its row, and a
   box moves its rows, in one move where both sides' rows are contiguous. */
static void copy(const struct rig_part *p) {
  size_t width = (size_t)p->copy.width, rows = (size_t)p->copy.rows;
  if (width == 0 || rows == 0) return;
  char *dst = (char *)(uintptr_t)p->copy.dst + p->copy.dst_offset;
  if (p->copy.fill) {
    memset(dst, p->copy.byte, width);
    return;
  }
  const char *src = (const char *)(uintptr_t)p->copy.src + p->copy.src_offset;
  if (p->copy.src_pitch == width && p->copy.dst_pitch == width) {
    memmove(dst, src, width * rows);
    return;
  }
  for (size_t i = 0; i < rows; i++)
    memmove(dst + i * p->copy.dst_pitch, src + i * p->copy.src_pitch, width);
}

/* Runs the parts in order, the C calls with no queue context, then makes [v]
   observable. Its handles are host addresses. A failed C call fails [v]. */
static int software_submit(void *self, uint64_t v,
                           const struct rig_wait *waits, int nwaits,
                           const struct rig_part *parts, int nparts,
                           void *scratch, uint8_t *args, const uint64_t *slots,
                           int nslots, uint64_t *times, const char **failure) {
  (void)waits;
  (void)nwaits;
  (void)nslots;
  struct software *s = self;
  int failed = 0;
  if (times != NULL) times[0] = rig_now_ns();
  for (int i = 0; i < nparts && !failed;) {
    const struct rig_part *p = &parts[i];
    if (p->kind == RIG_LAUNCH) {
      i = launch(parts, i, scratch, args, slots);
      continue;
    }
    if (p->kind == RIG_C_CALL)
      failed = rig_c_call(NULL, p, args, slots, v) != 0;
    else copy(p);
    i++;
  }
  if (times != NULL) times[1] = rig_now_ns();
  if (failed) {
    *failure = "a C call failed";
    return RIG_FAILED;
  }
  atomic_store_explicit(s->word, v, memory_order_release);
  return RIG_COMMITTED;
}

static const struct rig_driver software_driver = {
    software_room, software_submit, NULL, NULL, NULL};

/* A new software device's state, whose word lies at [v_word]. */
value caml_rig_software_new(value v_word) {
  struct software *s = malloc(sizeof *s);
  if (s == NULL) caml_raise_out_of_memory();
  s->driver = &software_driver;
  s->word = (_Atomic uint64_t *)Nativeint_val(v_word);
  return caml_copy_nativeint((intnat)s);
}

/* Frees the state [v_s] at its device's stop, after which rig calls none of
   its functions. */
value caml_rig_software_drop(value v_s) {
  free((void *)Nativeint_val(v_s));
  return Val_unit;
}
