/*---------------------------------------------------------------------------
   Copyright (c) 2026 The Raven authors. All rights reserved.
   SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*/

#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include <caml/alloc.h>
#include <caml/bigarray.h>
#include <caml/fail.h>
#include <caml/memory.h>
#include <caml/minor_gc.h>
#include <caml/mlvalues.h>

#include "nx_array.h"
#include "rig_edge.h"

/* The row of the dtype [code] in nx_dtype.h, as (name, bits, kind), or
   None past the last code. */
value nx_array_support_row(value code) {
  CAMLparam1(code);
  CAMLlocal2(row, name);
  intnat c = Long_val(code);
  if (c < 0 || c >= NX_DTYPE_COUNT) CAMLreturn(Val_none);
  nx_dtype_row r = nx_dtype_row_of((int)c);
  name = caml_copy_string(r.name);
  row = caml_alloc_tuple(3);
  Store_field(row, 0, name);
  Store_field(row, 1, Val_int(r.bits));
  Store_field(row, 2, Val_int(r.kind));
  CAMLreturn(caml_alloc_some(row));
}

/* The descriptor nx_read fills for the array [v], read for reading: its
   rank, flags and offset, then its extents and strides. It is copied into C
   memory under the claim, and boxed after nx_done. */
value nx_array_support_descriptor(value v) {
  CAMLparam1(v);
  CAMLlocal1(out);
  nx_operand in = {v, nx_array_dtype(v), 0};
  nx_array a;
  if (nx_read(1, &in, &a)) caml_failwith("nx_array_support_descriptor");
  int64_t got[3 + 2 * NX_MAX_RANK];
  int r = a.rank;
  got[0] = r;
  got[1] = a.flags;
  got[2] = a.offset;
  for (int i = 0; i < 2 * r; i++) got[3 + i] = a.dim[i];
  nx_done(1, &a);
  out = caml_alloc_tuple(3 + 2 * r);
  for (int i = 0; i < 3 + 2 * r; i++) Store_field(out, i, Val_long(got[i]));
  CAMLreturn(out);
}

/* The binary32 bits of the code [c] of the narrow float dtype [dt], as the
   decoder kernels call reads it. */
value nx_array_support_decode(value dt, value c) {
  float f = nx_bits_to_float((int)Long_val(dt), (uint32_t)Long_val(c));
  uint32_t i;
  memcpy(&i, &f, 4);
  return Val_long(i);
}

/* The bits a store of the int64 [v], or of the uint64 whose bits [v] holds,
   writes into an element of the narrow float [dt], rounded once. */
value nx_array_support_of_i64(value dt, value v) {
  return Val_long(
      nx_double_to_bits((int)Long_val(dt), nx_i64_odd(Int64_val(v))));
}

value nx_array_support_of_u64(value dt, value v) {
  return Val_long(
      nx_double_to_bits((int)Long_val(dt), nx_u64_odd((uint64_t)Int64_val(v))));
}

/* A kernel: z <- x + y over float32, through the door and the coalescer. */

static void add_loop(const nx_array *a, const nx_loop *l) {
  int r = l->rank;
  int64_t len = l->extent[r - 1];
  if (len == 0) return;
  int64_t idx[NX_MAX_RANK] = {0}, at[3];
  for (int k = 0; k < 3; k++) at[k] = l->first[k];
  float *z = (float *)a[0].base;
  const float *x = (const float *)a[1].base, *y = (const float *)a[2].base;
  int64_t sz = l->step[0][r - 1], sx = l->step[1][r - 1], sy = l->step[2][r - 1];
  for (;;) {
    for (int64_t j = 0; j < len; j++)
      z[at[0] + j * sz] = x[at[1] + j * sx] + y[at[2] + j * sy];
    int i = r - 2;
    for (; i >= 0; i--) {
      for (int k = 0; k < 3; k++) at[k] += l->step[k][i];
      if (++idx[i] < l->extent[i]) break;
      for (int k = 0; k < 3; k++) at[k] -= l->step[k][i] * l->extent[i];
      idx[i] = 0;
    }
    if (i < 0) return;
  }
}

value nx_array_support_max_numel(value unit) {
  (void)unit;
  return Val_long(NX_MAX_NUMEL);
}

value nx_array_support_codes(value unit) {
  CAMLparam1(unit);
  CAMLlocal1(r);
  static const int codes[] = {
      NX_OK,        NX_DECLINED,     NX_DTYPE,   NX_DEAD, NX_NOT_HOST,
      NX_READ_ONLY, NX_NOT_DISTINCT, NX_OVERLAP, NX_SHAPE,
  };
  int n = sizeof codes / sizeof codes[0];
  r = caml_alloc_tuple(n);
  for (int i = 0; i < n; i++) Store_field(r, i, Val_int(codes[i]));
  CAMLreturn(r);
}

value nx_array_support_add(value z, value x, value y) {
  nx_operand in[3] = {{z, NX_FLOAT32, 1}, {x, NX_FLOAT32, 0}, {y, NX_FLOAT32, 0}};
  nx_array a[3];
  nx_loop l;
  int e = nx_read(3, in, a);
  if (e) return Val_int(e);
  if (!(e = nx_coalesce(3, a, &l))) add_loop(a, &l);
  nx_done(3, a);
  return Val_int(e);
}

/* The most arrays read_all passes to nx_read: one past the most it reads,
   so that a call can pass its bound. */
#define READ_ALL (NX_MAX_OPERANDS + 1)

/* Reads the arrays [anys], Nx_array.any values, at most READ_ALL, through
   the door, the first written and the others read, and ends the read it
   admits. */
value nx_array_support_read_all(value anys) {
  nx_operand in[READ_ALL];
  nx_array a[READ_ALL];
  int n = (int)Wosize_val(anys);
  if (n > READ_ALL) caml_invalid_argument("read_all");
  for (int k = 0; k < n; k++) {
    value v = Field(anys, k);
    in[k] = (nx_operand){v, nx_array_dtype(v), k == 0};
  }
  int e = nx_read(n, in, a);
  if (!e) nx_done(n, a);
  return Val_int(e);
}

/* Reads [v] through the door, then empties the minor heap and compacts the
   major one while it holds the read, moving [v] and its buffer. */
extern value caml_gc_compaction(value);

value nx_array_support_collect(value v) {
  CAMLparam1(v);
  nx_operand in = {v, nx_array_dtype(v), 0};
  nx_array a;
  int e = nx_read(1, &in, &a);
  if (e) CAMLreturn(Val_int(e));
  in.array = Val_unit;
  v = Val_unit;
  caml_minor_collection();
  caml_gc_compaction(Val_unit);
  nx_done(1, &a);
  CAMLreturn(Val_int(NX_OK));
}

/* A bigarray of [n] int16, at most 120, over static memory [at] bytes past a
   16-byte boundary: misaligned for its elements if [at] is odd. */
value nx_array_support_int16_at(value at, value n) {
  static _Alignas(16) uint8_t bytes[256];
  intnat dim = Long_val(n);
  return caml_ba_alloc(CAML_BA_SINT16 | CAML_BA_C_LAYOUT | CAML_BA_EXTERNAL, 1,
                       bytes + Long_val(at), &dim);
}

/* Copies [len] bytes between host addresses and a bigarray, for an io
   device over bigarrays. */
value nx_array_support_blit_in(value ba, value at, value src, value len) {
  memcpy((uint8_t *)Caml_ba_data_val(ba) + Long_val(at),
         (const void *)Long_val(src), Long_val(len));
  return Val_unit;
}

value nx_array_support_blit_out(value ba, value at, value dst, value len) {
  memcpy((void *)Long_val(dst),
         (const uint8_t *)Caml_ba_data_val(ba) + Long_val(at), Long_val(len));
  return Val_unit;
}

/* Late: a device over host memory whose work runs only when a wait sleeps
   on it. Its word is the one rig gives its opener, and its values continue
   from the value that word holds. A submit queues its fills and records its
   value; the next sleep, or the stop, runs the queued fills in order and
   makes the last value the word's. Sleeps on two domains run the queue one at a time. A submit of no
   fill, and a sleep with none queued, take no lock: a submit raises
   [queued] before [last], so a sleep that reads a value then finds its
   fills queued. */

#define LATE_QUEUE 256

/* A queued fill, with its argument placed in a copy of its own: the
   submission's are the caller's, valid only during the submit. */
struct late_fill {
  int (*fill)(void *queue, void *arg, uint64_t v);
  uint64_t v;
  uint8_t *arg;
};

struct late {
  const struct rig_driver *driver;
  _Atomic uint64_t *word;
  _Atomic uint64_t last;
  _Atomic int queued;
  atomic_flag busy;
  struct late_fill queue[LATE_QUEUE];
};

/* A fill's argument copy, on 16 bytes as rig places arguments: cut from
   malloc's block, 16 bytes and a pointer longer, with malloc's address in
   the pointer below it, which arg_free gives back. */
#define ARG_ALIGN 16

static void *arg_alloc(size_t n) {
  void *base;
  if (n > SIZE_MAX - ARG_ALIGN - sizeof base) return NULL;
  base = malloc(n + ARG_ALIGN + sizeof base);
  if (base == NULL) return NULL;
  char *p = (char *)base + sizeof base;
  p += -(uintptr_t)p & (ARG_ALIGN - 1);
  memcpy(p - sizeof base, &base, sizeof base);
  return p;
}

static void arg_free(void *p) {
  if (p == NULL) return;
  void *base;
  memcpy(&base, (char *)p - sizeof base, sizeof base);
  free(base);
}

static void late_lock(struct late *l) {
  while (atomic_flag_test_and_set_explicit(&l->busy, memory_order_acquire))
    ;
}

static void late_unlock(struct late *l) {
  atomic_flag_clear_explicit(&l->busy, memory_order_release);
}

/* Makes [v] the word's unless it already shows a later value. */
static void late_show(struct late *l, uint64_t v) {
  uint64_t w = atomic_load_explicit(l->word, memory_order_relaxed);
  while (w < v && !atomic_compare_exchange_weak_explicit(
                      l->word, &w, v, memory_order_release,
                      memory_order_relaxed))
    ;
}

static rig_room_fn late_room;
static rig_submit_fn late_submit;
static rig_commit_fn late_commit;

/* No settle: the late device writes no times. No measures: it lists no
   counters. */
static const struct rig_driver late_driver = {late_room, late_submit,
                                              late_commit, NULL, NULL, NULL};

/* A Late device over the word at [v_word]. */
value nx_array_support_late_new(value v_word) {
  struct late *l = calloc(1, sizeof *l);
  if (l == NULL) caml_raise_out_of_memory();
  l->driver = &late_driver;
  l->word = (_Atomic uint64_t *)Nativeint_val(v_word);
  atomic_init(&l->last, atomic_load(l->word));
  atomic_flag_clear(&l->busy);
  return caml_copy_nativeint((intnat)l);
}

/* The host address of the Late device [self]'s word. */
value nx_array_support_late_word(value self) {
  return Val_long((intnat)((struct late *)Nativeint_val(self))->word);
}

value nx_array_support_late_publish(value self) {
  struct late *l = (struct late *)Nativeint_val(self);
  uint64_t v = atomic_load_explicit(&l->last, memory_order_acquire);
  if (atomic_load_explicit(&l->queued, memory_order_acquire) == 0) {
    late_show(l, v);
    return Val_unit;
  }
  late_lock(l);
  int n = atomic_load_explicit(&l->queued, memory_order_relaxed);
  for (int i = 0; i < n; i++) {
    l->queue[i].fill(NULL, l->queue[i].arg, l->queue[i].v);
    arg_free(l->queue[i].arg);
  }
  atomic_store_explicit(&l->queued, 0, memory_order_relaxed);
  late_show(l, atomic_load_explicit(&l->last, memory_order_acquire));
  late_unlock(l);
  return Val_unit;
}

value nx_array_support_late_signaled(value self) {
  struct late *l = (struct late *)Nativeint_val(self);
  return Val_long((intnat)atomic_load_explicit(l->word, memory_order_acquire));
}

/* Late runs fills only, as many as its queue holds. */
static int late_room(void *self, int nwaits, const struct rig_part *parts,
                     int n, void *scratch, const uint8_t *args) {
  (void)nwaits;
  (void)scratch;
  (void)args;
  struct late *l = self;
  for (int i = 0; i < n; i++)
    if (parts[i].kind != RIG_FILL)
      return RIG_NEVER;
  if (n > LATE_QUEUE) return RIG_NEVER;
  int q = atomic_load_explicit(&l->queued, memory_order_acquire);
  return q + n <= LATE_QUEUE ? RIG_FITS : RIG_LATER;
}

/* Submits run one at a time: rig hands a device one submission at once. */
static int late_submit(void *self, uint64_t v, const struct rig_wait *waits,
                       int nwaits, const struct rig_part *parts, int nparts,
                       void *scratch, uint8_t *args,
                       const uint64_t *slots, int nslots, uint64_t *times,
                       const char **failure) {
  (void)scratch;
  (void)times;
  (void)nslots;
  struct late *l = self;
  (void)waits;
  (void)nwaits;
  if (nparts == 0) {
    atomic_store_explicit(&l->last, v, memory_order_release);
    return RIG_COMMITTED;
  }
  uint8_t *arg[LATE_QUEUE];
  for (int i = 0; i < nparts; i++) {
    size_t n = rig_round16(parts[i].fill.args.params);
    arg[i] = arg_alloc(n > 0 ? n : 16);
    if (arg[i] == NULL) {
      for (int j = 0; j < i; j++) arg_free(arg[j]);
      *failure = "late: no memory for a fill's argument";
      return RIG_FAILED;
    }
    rig_params(arg[i], &parts[i].fill.args, args, slots);
  }
  late_lock(l);
  int q = atomic_load_explicit(&l->queued, memory_order_relaxed);
  for (int i = 0; i < nparts; i++)
    l->queue[q++] = (struct late_fill){parts[i].fill.fn, v, arg[i]};
  atomic_store_explicit(&l->queued, q, memory_order_release);
  atomic_store_explicit(&l->last, v, memory_order_release);
  late_unlock(l);
  return RIG_COMMITTED;
}

/* Each value's hand-over queues it to run at the next sleep: a commit does
   nothing. */
static int late_commit(void *self, uint64_t v, const char **failure) {
  (void)self;
  (void)v;
  (void)failure;
  return RIG_OK;
}


/* [v_n] bytes and 64 more, so the region can start on a multiple of 64; 0
   if malloc fails. */
value nx_array_support_malloc(value v_n) {
  return Val_long((intnat)malloc((size_t)Long_val(v_n) + 64));
}

value nx_array_support_free(value v_p) {
  free((void *)Long_val(v_p));
  return Val_unit;
}

/* A fill storing bytes: its argument is the destination's host address and
   the number of bytes, two 64-bit words, then the bytes. */
static int store(void *queue, void *arg, uint64_t v) {
  (void)queue;
  (void)v;
  uint64_t dst, n;
  memcpy(&dst, arg, 8);
  memcpy(&n, (uint8_t *)arg + 8, 8);
  memcpy((void *)(uintptr_t)dst, (uint8_t *)arg + 16, (size_t)n);
  return 0;
}

value nx_array_support_store(value unit) {
  (void)unit;
  return caml_copy_nativeint((intnat)&store);
}
