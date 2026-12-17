/*---------------------------------------------------------------------------
   Copyright (c) 2026 The Raven authors. All rights reserved.
   SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*/

/* Arrays from C.

   A host kernel reads arrays only through the door: nx_read checks every
   operand of a call and claims every operand's memory, or refuses and claims
   none, then waits under the claims for the device work on them; the kernel
   runs over the descriptors nx_read filled, and nx_done ends the claims:

     nx_operand in[3] = { { vz, dt, 1 }, { vx, dt, 0 }, { vy, dt, 0 } };
     nx_array a[3];
     nx_loop l;
     int e = nx_read(3, in, a);
     if (e) return Val_int(e);
     if (!(e = nx_coalesce(3, a, &l))) run(&l);
     nx_done(3, a);
     return Val_int(e);

   The kernel answers Val_int of a code, an Nx_array.answer: NX_OK is Done,
   NX_DECLINED a case the kernel does not compute, and every other code a
   refusal, which Nx_array.refused raises.

   A descriptor's element at index (i0, …, ik-1), 0 <= ij < dim[j], lies at
   position offset + Σ ij·dim[rank + j], counted in elements from base, as
   Layout places it (layout.mli). */

#ifndef NX_ARRAY_H
#define NX_ARRAY_H

#include <stddef.h>
#include <stdint.h>

#include <caml/memory.h>
#include <caml/mlvalues.h>

#include "nx_dtype.h"

/* On Windows each library's stubs are a DLL, which flexdll links when a
   bytecode program or a toplevel loads it. A direct call reaches 2 GiB, and
   another DLL may lie farther. Outside nx.array these functions are dllimport,
   so each call goes through a pointer, which reaches any address. nx.array's
   dune defines NX_ARRAY_EXTERN as extern for its own C. */
#ifndef NX_ARRAY_EXTERN
#ifdef _WIN32
#define NX_ARRAY_EXTERN __declspec(dllimport) extern
#else
#define NX_ARRAY_EXTERN extern
#endif
#endif

#define NX_MAX_RANK 32
/* The length of the door's runs, Nx_array.max_operands, which nx_array.ml
   sets to the same number. It is 18 because a run of that many operands
   keeps other domains waiting to collect for about one unloaded core's
   copy of 1 MiB, the bound the door promises. A loop (nx_loop) and a
   block of one (cpu.h) hold that many operands in tables of their own; a
   kernel of more lays its loop out in tables it sizes (nx_coalesce_into). */
#define NX_MAX_OPERANDS 18

/* A layout's flags, computed when it is made. */
enum {
  NX_CONTIGUOUS = 1, /* Layout.is_contiguous */
  NX_DISTINCT = 2,   /* Layout.is_distinct */
  NX_EMPTY = 4       /* no element */
};

/* Codes: the constructors of Nx_array.answer, in its order. */

enum {
  NX_OK,           /* Done */
  NX_DECLINED,     /* the kernel does not compute the case */
  NX_DTYPE,        /* an operand's dtype is not the one named */
  NX_DEAD,         /* an operand's buffer is dead */
  NX_NOT_HOST,     /* the host does not address an operand's memory */
  NX_READ_ONLY,    /* a written operand's memory is Read */
  NX_NOT_DISTINCT, /* a written operand reaches a position twice */
  NX_OVERLAP,      /* a written operand shares a byte with another written
                      operand, or a read one not identical to it */
  NX_SHAPE         /* the operands do not fit the operation: their number,
                      or their shapes */
};

/* The door

   From nx_read to nx_done, each operand's memory is claimed and its buffer
   is a local root of the domain: a kernel needs no CAMLparam to keep its
   operands reachable. A descriptor holds no pointer into the OCaml heap, so
   it stays valid when the kernel allocates or releases the domain lock. In
   return the kernel keeps these rules:

   - nx_read may wait for device work, which runs OCaml code: the collector,
     signal handlers, other threads, the device's driver. A kernel that calls
     it is an external that is not [@@noalloc], and keeps as a root
     registered with CAMLparam every OCaml value other than its operands that
     it uses after nx_read. nx_read raises what Rig.Buffer.wait raises,
     holding no claim: the kernel acquires nothing before it that must be
     undone.
   - nx_read and nx_done run on one thread, with the domain lock held;
     past NX_MAX_OPERANDS operands, nx_read_each and nx_done release it
     between runs of them and take it back.
   - Descriptors stay where nx_read filled them, in the frame of the C
     function that called it, and are passed by pointer, never copied or
     moved, until nx_done.
   - nx_done runs once per successful nx_read, never after a refusal or a
     raise, before that function returns or raises.
   - nx_read and nx_done nest with root frames as CAMLparam and CAMLreturn
     do: a frame registered before nx_read is popped after nx_done, and one
     registered after nx_read is popped before nx_done. A kernel registers
     its roots with CAMLparam before it calls nx_read. nx_done ends the
     process if it finds the descriptors' roots popped.
   - While the domain lock is released, the kernel reads no OCaml value. */

/* An operand of a call: an OCaml array, the dtype the kernel's loads assume,
   and whether the kernel writes it. nx_read reads [array] while it runs;
   the descriptor it fills is what the kernel uses after. */
typedef struct {
  value array;
  int dtype;
  int written;
} nx_operand;

/* Layout.max_numel: a descriptor's extents, the product of its extents
   other than 0, and the end of its span are at most NX_MAX_NUMEL. A product
   of any of its extents, a position times a width of at most 128 bits, and
   a sum of a few of these fit in an int64_t, unchecked. */
#define NX_MAX_NUMEL ((int64_t)1 << 53)

/* An operand, read: its descriptor. [base] is NULL for an operand with no
   element. */
typedef struct {
  uint8_t *base; /* host address of the buffer's first byte */
  int dtype, bits, rank, flags;
  int64_t offset;               /* elements from base */
  int64_t dim[2 * NX_MAX_RANK]; /* rank extents, then rank strides */
  /* Read-only: a read operand identical to a written one. The kernel
     writes its bytes, so it may read it at an index only before it writes
     that index. */
  int alias;
  /* Whether the operand lies over memory that something other than its
     device holds, such as a file's pages a load maps
     (rig_buffer_borrowed): a read of it may wait on the system. */
  int borrowed;
  /* Private: the claimed buffer, a local root until nx_done, and the
     claim's answer (enum rig_claim): nx_read waits for device work on it
     unless RIG_CLAIMED. */
  value buffer;
  int wait;
  struct caml__roots_block roots;
  struct caml__roots_block **local; /* the domain's local roots */
} nx_array;

/* The dtype of the OCaml array [v], a code. */
NX_ARRAY_EXTERN int nx_array_dtype(value v);

/* The layout of the array [v], an Nx_array.t, read without a claim: its
   rank, then at [dim] its [rank] extents and its [rank] strides, as
   nx_array's dim holds them, and at [offset] its first element, in
   elements. [dim] holds 2 · NX_MAX_RANK. It reads [v] alone and allocates
   nothing; what it writes is C memory, so it stays valid after [v]
   moves. */
NX_ARRAY_EXTERN int nx_array_layout(value v, int64_t *dim, int64_t *offset);

/* Reads the [n] operands [in], at most NX_MAX_OPERANDS, into [out] and
   answers NX_OK, or answers why it refuses one, claims nothing and leaves
   [out] unspecified. With no operand it answers NX_OK; past
   NX_MAX_OPERANDS it answers NX_SHAPE, since the door lets other domains
   collect between runs of that many, which moves the values [in] holds.
   Such a call reads its operands through nx_read_each. It allocates
   nothing. It checks in this order and answers the first refusal: each
   operand's dtype; then each operand's claim of its memory, for writing if
   written: NX_DEAD if its buffer is dead, NX_READ_ONLY if a written
   operand's buffer admits only Read; then, per operand, that a written one is NX_DISTINCT and that the
   host addresses one with an element; then that a written operand shares
   no byte with another written operand, nor with a read operand unless the
   two are identical: one width, and every index at one byte (equal extents
   and strides, one first bit). A read operand identical to a written one
   is claimed too, as its own memory, which may be another than the
   written one's. Under the claims it waits for the device work each
   operand's access must follow, as Rig.Buffer.wait does; this alone runs
   OCaml code, and only while such work is unfinished. If the wait raises,
   as Rig.Lost does for a lost device, nx_read releases every claim and
   raises it. */
NX_ARRAY_EXTERN int nx_read(int n, const nx_operand *in, nx_array *out);

/* nx_read over operands that a function gives, of any number, such as an
   assembly's pieces: operand k is what [operand(ctx, k, &in)] writes,
   called in order with the lock held as its run begins. Past
   NX_MAX_OPERANDS operands the door reads them in runs of NX_MAX_OPERANDS,
   and releases the domain lock and takes it back between two runs, so
   that however many they are, no stretch of their reading keeps another
   domain waiting to collect longer than a run's; a release may move OCaml
   values, so [operand] reads them only through roots, the kernel's
   CAMLparam ones. It answers NX_OK, or a refusal, which nx_read_each
   answers having claimed nothing. Its checks are nx_read's in nx_read's
   order, [operand]'s refusal with the dtypes'. Past NX_MAX_OPERANDS it
   allocates, before any claim, and raises Out_of_memory if host memory
   runs out. */
NX_ARRAY_EXTERN int
nx_read_each(int n, int (*operand)(void *ctx, int k, nx_operand *in), void *ctx,
             nx_array *out);

/* Releases the domain lock and takes it back, so that other domains
   collect in between, as the door does between runs: a held loop over
   many items calls it every few. It runs no signal handler, whose raise
   would leave claims held. A release may move OCaml values: the loop reads
   them again from roots. */
NX_ARRAY_EXTERN void nx_let_collect(void);

/* Frees [p], which may be NULL, with the domain lock released: a table
   sized by a count of operands or items, whose pages the system takes
   time in proportion to return. */
NX_ARRAY_EXTERN void nx_free_released(void *p);

/* Allocates [n] bytes, at least one, as malloc does, NULL if host memory
   runs out, and writes a byte of each of their pages, all with the domain
   lock released: a table sized by a count of operands or items, whose pages
   the system maps on their first write, zeroing each, and 2 MiB at once
   where it maps huge pages (Linux's transparent huge pages), longer than
   the copy a held stretch allows. An allocator may also take time in
   proportion to [n], as AddressSanitizer's does, writing a byte of shadow
   for every 8. */
NX_ARRAY_EXTERN void *nx_alloc_released(size_t n);

/* Releases the claims of the [n] operands a successful nx_read or
   nx_read_each filled and unlinks their roots. Past NX_MAX_OPERANDS, it
   releases the domain lock and takes it back between runs of them, as
   nx_read_each does: the kernel reads what it uses after nx_done through
   roots. */
NX_ARRAY_EXTERN void nx_done(int n, nx_array *a);

/* Coalescing */

/* A loop over operands of one shape: [rank] axes, at least one, of
   [extent]s; operand k's element at a loop index is at first[k] + Σ
   index·step[k], in elements from its base. A loop with no element has
   extent[0] = 0; one of one element has rank 1 and extent 1. */
typedef struct {
  int rank;
  int64_t extent[NX_MAX_RANK];
  int64_t step[NX_MAX_OPERANDS][NX_MAX_RANK]; /* elements */
  int64_t first[NX_MAX_OPERANDS];             /* elements from base */
} nx_loop;

/* Fills [l] for the [n] operands [a] and answers NX_OK, or answers
   NX_SHAPE if [n] is not in [1, NX_MAX_OPERANDS] or their shapes differ.
   The loop keeps the C order of indices: axes are dropped and merged,
   never reordered. */
NX_ARRAY_EXTERN int nx_coalesce(int n, const nx_array *a, nx_loop *l);

/* nx_coalesce of any number [n] of operands, at least 1, into tables of
   [n] rows that the caller sizes: the loop's rank into [rank], its
   extents into [extent], of NX_MAX_RANK, operand k's steps into step[k]
   and its first position into first[k]. Answers NX_OK, or NX_SHAPE if [n]
   is below 1 or the shapes differ. */
NX_ARRAY_EXTERN int
nx_coalesce_into(int n, const nx_array *a, int *rank, int64_t *extent,
                 int64_t (*step)[NX_MAX_RANK], int64_t *first);

/* Coalesces in place the loop of [n] operands over [rank] axes, [rank] 0
   or more: their [extent]s and operand k's steps step[k], by axis. Drops
   the axes of extent 1 and merges an axis into the one before it where
   every operand's step there is this axis's step times its extent,
   keeping the C order. Answers the merged rank, at least 1: a loop with no
   element has rank 1, extent[0] = 0 and every step 0; one of one element,
   a rank-0 loop included, rank 1, extent 1 and every step 0. nx_coalesce's
   loop is this over its operands' shapes and strides. */
NX_ARRAY_EXTERN int nx_coalesce_dims(int n, int rank, int64_t *extent,
                                     int64_t (*step)[NX_MAX_RANK]);

/* Coverings

   Whether regions of a shape leave none of its indices out, as an
   assembly asks to skip filling what its pieces do not hold. A region is
   [r] Move.ranges, each its start, count and step as int64_t, that fit
   the shape as Move.Slice takes them. The regions cover it where one of
   them holds every index, or where those with an index are disjoint and
   hold as many indices as the shape. Two ranges are disjoint where their
   spans are, and, where their step sizes are equal or one holds a single
   element, also where their residues differ. Two ranges of more than one
   element whose step sizes differ and whose spans overlap count as
   meeting. So regions whose ranges are intervals (a step of ±1, or one
   element) are answered exactly, and stepped regions may be found not to
   cover a shape they cover.

   Interval regions are compared through their corners, in
   O(n·2^p·log n) for n regions with an index that cut p axes, up to
   NX_TILE_AXES cut axes: boxes inside a shape tile it exactly where the
   sum of their indicator functions is the shape's. Along an axis,
   [lo, hi)'s indicator is H(x - lo) - H(x - hi), H the step at 0, so a
   box's is a sum over its corners c of ±Π H(x - c), negative where an odd
   number of c's coordinates are upper bounds; those orthant functions are
   independent, one per point, so the boxes tile the shape exactly where
   each point's signs, over the boxes' corners and the shape's negated,
   sum to 0. An axis no box cuts drops out of both sides. Past NX_TILE_AXES
   cut axes, or with a stepped region, each pair is compared, in
   O(n²·rank). */

#define NX_TILE_AXES 4

/* Whether the range [x], a Move.range's start, count and step, keeps
   elements of an axis of extent [d], as Move.Slice takes it. */
static inline int nx_range_fits(const int64_t *x, int64_t d) {
  int64_t start = x[0], count = x[1], step = x[2], last;
  if (step == 0 || count < 0) return 0;
  if (count == 0) return 1;
  if (__builtin_mul_overflow(count - 1, step, &last) ||
      __builtin_add_overflow(start, last, &last))
    return 0;
  return start >= 0 && start < d && last >= 0 && last < d;
}

/* Whether the [n] regions [ranges], region j's range along axis i at
   ranges[3·(j·rank + i)], cover the shape [shape] of [rank] axes: 1 if
   they are found to, else 0. The answer is 0 without the comparison where
   that would take a core more than [worth] ns, what the caller saves by a
   1, or where host memory runs out. The regions must fit [shape]
   (nx_range_fits), and its elements an int64_t. Reads C data alone, so it
   may run with the domain lock released. */
NX_ARRAY_EXTERN int nx_covers(int n, int rank, const int64_t *shape,
                              const int64_t *ranges, double worth);

/* Sub-byte elements

   Element p of a dtype of [bits] bits (1 or 4) is bits p·bits to p·bits +
   bits - 1 of the bytes from [base], LSB first. A store is one
   compare-and-swap of its byte and a load one relaxed atomic load of it, so
   threads may load and store elements of one byte at once: no store loses
   another element's bits, and no load sees an element no store wrote. */

static inline uint32_t nx_sub_load(const uint8_t *base, int bits, int64_t p) {
  uint64_t bit = (uint64_t)p * (uint64_t)bits;
  uint8_t byte = __atomic_load_n(base + (bit >> 3), __ATOMIC_RELAXED);
  return (byte >> (bit & 7)) & ((1u << bits) - 1);
}

/* Stores the bits of [set] under [mask] into [*byte], keeping its other
   bits, with one compare-and-swap. */
static inline void nx_sub_put(uint8_t *byte, uint8_t mask, uint8_t set) {
  uint8_t old = __atomic_load_n(byte, __ATOMIC_RELAXED);
  set &= mask;
  while (!__atomic_compare_exchange_n(byte, &old,
                                      (uint8_t)((old & ~mask) | set), 1,
                                      __ATOMIC_RELAXED, __ATOMIC_RELAXED))
    ;
}

/* Stores the low [bits] of [v] at element [p]. */
static inline void nx_sub_store(uint8_t *base, int bits, int64_t p,
                                uint32_t v) {
  uint64_t bit = (uint64_t)p * (uint64_t)bits;
  uint8_t mask = (uint8_t)(((1u << bits) - 1) << (bit & 7));
  nx_sub_put(base + (bit >> 3), mask, (uint8_t)((v << (bit & 7)) & mask));
}

/* Runs of sub-byte elements

   The [n] elements from element [p], one per byte; [p] is at least 0, and
   a run of no element touches no byte. A run's whole bytes hold only its
   elements and are plain loads and stores; a byte it shares with other
   elements, at either end, is one atomic load or one compare-and-swap. */

/* Reads the elements of [dt], a sub-byte dtype, into [dst]: int4's
   sign-extended, the others' zero-extended. Both runs are always inlined,
   so that a caller that passes a constant [dt] or [bits] gets a loop over
   whole bytes the compiler vectorises. */
static inline __attribute__((always_inline)) void nx_sub_unpack_run(
    const uint8_t *base, int dt, int64_t p, uint8_t *dst, int64_t n) {
  int bits = dt == NX_BIT ? 1 : 4, per = 8 / bits;
  uint32_t mask = (1u << bits) - 1, half = dt == NX_INT4 ? 8 : 0;
  int64_t i = 0;
#define NX_EXTEND(v) ((uint8_t)((((v) & mask) ^ half) - half))
  for (; i < n && (p + i) % per != 0; i++)
    dst[i] = NX_EXTEND(nx_sub_load(base, bits, p + i));
  const uint8_t *b = base + (p + i) / per;
  int64_t whole = (n - i) / per;
  if (bits == 4)
    for (int64_t k = 0; k < whole; k++, i += 2) {
      dst[i] = NX_EXTEND(b[k]);
      dst[i + 1] = NX_EXTEND(b[k] >> 4);
    }
  else
    for (int64_t k = 0; k < whole; k++, i += 8)
      for (int j = 0; j < 8; j++) dst[i + j] = NX_EXTEND(b[k] >> j);
  for (; i < n; i++) dst[i] = NX_EXTEND(nx_sub_load(base, bits, p + i));
#undef NX_EXTEND
}

/* Writes the low [bits] of each byte of [src] to the elements. */
static inline __attribute__((always_inline)) void nx_sub_pack_run(
    uint8_t *base, int bits, int64_t p, const uint8_t *src, int64_t n) {
  if (n <= 0) return;
  int per = 8 / bits;
  uint32_t mask = (1u << bits) - 1;
  int64_t i = 0;
  /* The elements of the first byte, if the run starts inside it. */
  if (p % per != 0) {
    int at = (int)(p % per) * bits;
    uint8_t m = 0, set = 0;
    for (; i < n && (p + i) % per != 0; i++, at += bits) {
      m |= (uint8_t)(mask << at);
      set |= (uint8_t)((src[i] & mask) << at);
    }
    nx_sub_put(base + p / per, m, set);
  }
  uint8_t *b = base + (p + i) / per;
  int64_t whole = (n - i) / per;
  if (bits == 4)
    for (int64_t k = 0; k < whole; k++, i += 2)
      b[k] = (uint8_t)((src[i] & 15) | (src[i + 1] << 4));
  else
    for (int64_t k = 0; k < whole; k++, i += 8) {
      uint8_t x = 0;
      for (int j = 0; j < 8; j++) x |= (uint8_t)((src[i + j] & 1) << j);
      b[k] = x;
    }
  /* The elements of the last byte, if the run ends inside it. */
  if (i < n) {
    uint8_t m = 0, set = 0;
    for (int at = 0; i < n; i++, at += bits) {
      m |= (uint8_t)(mask << at);
      set |= (uint8_t)((src[i] & mask) << at);
    }
    nx_sub_put(b + whole, m, set);
  }
}

/* Copies the [len] elements of [bits] bits from positions [ps], [ps + ss],
   … of [s] to positions [pd], [pd + 1], … of [d]. The whole bytes of [d]
   come from memcpy when both runs start at one bit of a byte, from two
   bytes of [s] shifted when they start at different bits, and packed from
   loads otherwise. Out of line, so that the walks that call it stay
   small. */
NX_ARRAY_EXTERN void nx_sub_copy_run(uint8_t *d, int64_t pd, const uint8_t *s,
                                     int64_t ps, int64_t ss, int64_t len,
                                     int bits);

/* Writes the low [bits] of [v] to every element: the bytes the run holds
   whole all at once, a byte of [v] repeated. */
static inline void nx_sub_fill_run(uint8_t *base, int bits, int64_t p,
                                   int64_t n, uint32_t v) {
  int per = 8 / bits;
  int64_t i = 0;
  for (; i < n && (p + i) % per != 0; i++) nx_sub_store(base, bits, p + i, v);
  uint8_t byte = bits == 1 ? (uint8_t)-(v & 1) : (uint8_t)((v & 15) * 0x11);
  uint8_t *b = base + (p + i) / per;
  int64_t whole = (n - i) / per;
  for (int64_t k = 0; k < whole; k++) b[k] = byte;
  for (i += whole * per; i < n; i++) nx_sub_store(base, bits, p + i, v);
}

#endif /* NX_ARRAY_H */
