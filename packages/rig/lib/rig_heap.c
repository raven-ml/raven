/*---------------------------------------------------------------------------
   Copyright (c) 2026 The Raven authors. All rights reserved.
   SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*/

/* The host's memory, the pace of the collector, and release lists. Only a
   copy of 64 KiB or more releases the runtime. */

#define _GNU_SOURCE

#include <stdbool.h>
#include <stdlib.h>
#include <string.h>

#define CAML_NAME_SPACE
#include <caml/alloc.h>
#include <caml/bigarray.h>
#include <caml/custom.h>
#include <caml/domain_state.h>
#include <caml/fail.h>
#include <caml/gc_ctrl.h>
#include <caml/memory.h>
#include <caml/minor_gc.h>
#include <caml/misc.h>
#include <caml/mlvalues.h>
#include <caml/signals.h>
#include <caml/threads.h>
#include <caml/version.h>

#ifdef _WIN32
#include <windows.h>
#else
#include <unistd.h>
#endif
#if defined(__APPLE__)
#include <sys/sysctl.h>
#elif defined(__linux__)
#include <stdio.h>
#endif

#if defined(__x86_64__)
#include <cpuid.h>
#endif

#include "rig_pool.h"
#include "rig_stubs.h"

/* A variable [x.v] on lines of its own. Domains write this file's
   variables while others make and drop host buffers, and a variable on a
   line another domain writes misses at each such write: every one written
   after [caml_rig_heap_init] is LINED, or sits in a struct aligned as one.
   The alignment rounds the struct's size up to whole lines, so no other
   variable, of this file or another, shares them. Two counters one step
   writes, as a reservation's and a buffer's made bytes, are faster apart
   too: on fudge (Core Ultra 5 235), a 16-byte host buffer created on each
   of eight domains took 919 ns with the two on one line, 645 ns apart. */
#define LINED(t)                                                               \
  struct {                                                                     \
    _Alignas(RIG_LINE_BYTES) t v;                                              \
  }

/* The host's instruction set: the one this code is compiled for, named as
   Linux's uname names it, but arm64, which macOS's name is; "" for one this
   file does not list. The compiler names it: the system's uname names the
   kernel's, which a 32-bit process on a 64-bit kernel does not run. */
value caml_rig_instruction_set(value unit) {
  (void)unit;
#if defined(__x86_64__) || defined(_M_X64)
  return caml_copy_string("x86_64");
#elif defined(__aarch64__) || defined(_M_ARM64)
  return caml_copy_string("arm64");
#elif defined(__powerpc64__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
  return caml_copy_string("ppc64le");
#elif defined(__powerpc64__)
  return caml_copy_string("ppc64");
#elif defined(__s390x__)
  return caml_copy_string("s390x");
#elif defined(__riscv) && __riscv_xlen == 64
  return caml_copy_string("riscv64");
#elif defined(__loongarch64)
  return caml_copy_string("loongarch64");
#else
  return caml_copy_string("");
#endif
}

/* Whether macOS states that the processor has FEAT_FP16, half-precision
   arithmetic in floating point and Advanced SIMD, as
   hw.optional.arm.FEAT_FP16; false on another system. Linux states it as
   HWCAP_FPHP and HWCAP_ASIMDHP, which rig reads once a run on Linux arm64
   has checked them. */
value caml_rig_arm64_fp16(value unit) {
  (void)unit;
#if defined(__APPLE__) && defined(__aarch64__)
  int has = 0;
  size_t size = sizeof has;
  if (sysctlbyname("hw.optional.arm.FEAT_FP16", &has, &size, NULL, 0) != 0)
    return Val_false;
  return Val_bool(has == 1);
#else
  return Val_false;
#endif
}

/* The words that the x86-64 psABI's levels read ([cpu.ml]): CPUID.01H:ECX,
   CPUID.07H.00H:EBX, CPUID.80000001H:ECX and the low half of XCR0, each 0
   where the processor has no such leaf. XGETBV runs only where
   CPUID.01H:ECX.OSXSAVE[27] is 1, which enables it (Intel SDM vol. 1, §14.3),
   and XCR0 is 0 otherwise. All four are 0 off x86-64. */
value caml_rig_x86_words(value unit) {
  (void)unit;
  uint32_t w[4] = {0, 0, 0, 0};
#if defined(__x86_64__)
  unsigned a, b, c, d;
  if (__get_cpuid(1, &a, &b, &c, &d)) w[0] = c;
  if (__get_cpuid_count(7, 0, &a, &b, &c, &d)) w[1] = b;
  if (__get_cpuid(0x80000001, &a, &b, &c, &d)) w[2] = c;
  if ((w[0] >> 27) & 1) {
    unsigned lo, hi;
    __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    (void)hi;
    w[3] = lo;
  }
#endif
  value words = caml_alloc_tuple(4);
  for (int i = 0; i < 4; i++) Store_field(words, i, Val_long((intnat)w[i]));
  return words;
}

/* Release lists

   A resource a device must release once nothing reaches it has a token, a
   custom block that the values using the resource hold. The token's node
   keeps the resource's release record, an OCaml value that does not reach
   the token, as a generational global root. When the collector frees the
   token, in whichever domain sweeps it, its finaliser links the node onto
   its device's list, with no allocation and no lock. A drain routes the
   records one at a time from the list's hand, which it refills from the
   list, under the device's lock: a record leaves the hand in the section
   that stores it in its home, so an exception never drops one. A device's
   list lies in its C record, and counts the tokens made for it whose
   records its drains have not yet routed: the device keeps its slot, and so
   its record, while one remains. */

struct release_node {
  struct release_node *next;
  value record;
};

/* A token holds [mem] bytes, counted in its list's [born] while it is
   unlinked, and the list's [seen] when it was made. */
struct token {
  _Atomic(struct release_list *) list;
  struct release_node *node;
  intnat mem;
  uintnat seen;
};

/* A new, empty release list of no device, never freed. */
value caml_rig_release_list(value unit) {
  (void)unit;
  struct release_list *l = calloc(1, sizeof *l);
  if (l == NULL) caml_raise_out_of_memory();
  return Val_long((intnat)l);
}

/* Set once a token links onto the list of a device whose stop returned, and
   at each stop and fork: the next drain of any device clears it and drains
   each device whose stop returned and whose list holds records
   ([caml_rig_ended_linked]), and sets it again if that drain raises. No
   call on such a device is due, so its collected memory and kept values
   would otherwise wait for the out-of-memory ladder. */
static LINED(_Atomic int) ended_linked;

/* A link that reads [ended] before it is set is seen by whichever drain
   reads [ended_linked] after this fence: the stop's own, or, if the stop
   raised, the next drain of any device. The link's exchange and read are
   sequentially consistent, so the link precedes the fence, and a read of
   the list after the fence sees the node. */
void rig_release_ended(struct release_list *l) {
  atomic_store(&l->ended, 1);
  atomic_thread_fence(memory_order_seq_cst);
  atomic_store(&ended_linked.v, 1);
}

/* Links the node of the token [t] onto its list, once: a token its list
   refused, never made or already linked has no list. The link takes the list
   in one exchange, so of two links on two domains one links the node. */
static void token_link(struct token *t) {
  struct release_list *l =
      atomic_exchange_explicit(&t->list, NULL, memory_order_relaxed);
  if (l == NULL) return;
  /* A token made three looks or more ago no longer counts in [born]. */
  if (atomic_load_explicit(&l->seen, memory_order_relaxed) - t->seen < 3)
    atomic_fetch_sub_explicit(&l->born[t->seen % 3], t->mem,
                              memory_order_relaxed);
  struct release_node *n = t->node;
  struct release_node *head =
      atomic_load_explicit(&l->head, memory_order_relaxed);
  do
    n->next = head;
  while (!atomic_compare_exchange_weak_explicit(
      &l->head, &head, n, memory_order_seq_cst, memory_order_relaxed));
  if (atomic_load(&l->ended)) atomic_store(&ended_linked.v, 1);
}

/* Whether a token linked onto the list of a device whose stop returned, or
   a stop returned, since the last call that answered [true]. */
value caml_rig_ended_linked(value unit) {
  (void)unit;
  if (atomic_load_explicit(&ended_linked.v, memory_order_relaxed) == 0)
    return Val_false;
  return Val_bool(atomic_exchange(&ended_linked.v, 0));
}

/* Asks the next drain again, for a drain of those devices that raised. */
value caml_rig_ended_rearm(value unit) {
  (void)unit;
  atomic_store(&ended_linked.v, 1);
  return Val_unit;
}

static void token_finalize(value v) { token_link(Data_custom_val(v)); }

/* The number of major cycles seen ended ([slice_end]). */
static LINED(_Atomic uintnat) cycles_seen;

/* Looks again if a major cycle ended since [l]'s last look: the counts of
   [born] for the cycles that look skipped to start at zero. Of several
   domains, one looks. A domain that read [ended] before a cycle ended may
   find [seen] already past it, from another domain's look: it leaves
   [seen], which only moves forward. */
static void look(struct release_list *l) {
  uintnat ended = atomic_load_explicit(&cycles_seen.v, memory_order_relaxed);
  uintnat seen = atomic_load_explicit(&l->seen, memory_order_relaxed);
  if ((intnat)(ended - seen) <= 0 ||
      !atomic_compare_exchange_strong_explicit(&l->seen, &seen, ended,
                                               memory_order_relaxed,
                                               memory_order_relaxed))
    return;
  for (uintnat c = seen + 1; c <= ended && c - seen <= 3; c++)
    atomic_store_explicit(&l->born[c % 3], 0, memory_order_relaxed);
}

/* The bytes [l]'s tokens hold that its looks have not found live: those of
   tokens made since the cycle end before its last look. A token older than
   that and still held was live when the last cycle began marking, or was
   dropped before and waits for the current cycle's sweep, which OCaml 5
   gives the garbage a cycle found. So the read can count recently dropped
   old memory as live, until that sweep, never garbage made since. It reads
   the counts without a lock, so it may be off by what other domains make
   or link meanwhile, which changes only how soon the collector runs. */
value caml_rig_release_unconfirmed(value v_list) {
  struct release_list *l = (struct release_list *)Long_val(v_list);
  look(l);
  uintnat seen = atomic_load_explicit(&l->seen, memory_order_relaxed);
  intnat now = atomic_load_explicit(&l->born[seen % 3], memory_order_relaxed);
  intnat before =
      atomic_load_explicit(&l->born[(seen + 2) % 3], memory_order_relaxed);
  return Val_long((now > 0 ? now : 0) + (before > 0 ? before : 0));
}

/* The bytes [l]'s tokens hold of those made in the cycle before the two that
   [caml_rig_release_unconfirmed] read, as of its last look, which the ceiling
   leaves out of its live bytes too ([caml_rig_release_complete]). */
value caml_rig_release_oldest(value v_list) {
  struct release_list *l = (struct release_list *)Long_val(v_list);
  uintnat seen = atomic_load_explicit(&l->seen, memory_order_relaxed);
  intnat oldest =
      atomic_load_explicit(&l->born[(seen + 1) % 3], memory_order_relaxed);
  return Val_long(oldest > 0 ? oldest : 0);
}

static struct custom_operations token_ops = {
    "rig.token",        token_finalize,
    custom_compare_default,     custom_hash_default,
    custom_serialize_default,   custom_deserialize_default,
    custom_compare_ext_default, custom_fixed_length_default};

/* The runtime's bound on the memory of a custom block allocated young.
   This file declares the runtime's symbols that no header gives a library
   with CAMLextern, as the headers declare theirs: on Windows a stub DLL
   loaded at run time then reaches each through a pointer, which flexdll
   links at any distance from the executable. */
CAMLextern _Atomic uintnat caml_custom_minor_max_bsz;

/* Half the host's last-level cache, which [caml_rig_heap_init] reads once
   ([program_bound]). */
static size_t heap_cycle_floor;

/* The buffers of one size that the program's bound holds at least ("Pacing
   the collector" below). */
#define CHAIN_BUFFERS 3

/* The share of [room] bytes left in a budget that the collector applies to
   its heap: [custom_major_ratio] / 150 of them. */
static mlsize_t room_share(mlsize_t room) {
  uintnat ratio =
      atomic_load_explicit(&caml_custom_major_ratio, memory_order_relaxed);
  return room / 150 * ratio;
}

/* The memory a major cycle is due after for the program's own memory, for a
   buffer of [mem] bytes, with [live] bytes of it held in buffers:
   [caml_custom_get_max_major], the major heap's bytes over 150 times the
   ratio, plus the same share of [live]; at least [heap_cycle_floor], and at
   least [CHAIN_BUFFERS] buffers of [mem] bytes up to [cap] ("Pacing the
   collector" below). */
static mlsize_t program_bound(mlsize_t mem, mlsize_t live, mlsize_t cap) {
  uintnat ratio =
      atomic_load_explicit(&caml_custom_major_ratio, memory_order_relaxed);
  mlsize_t share = caml_custom_get_max_major() + live / 150 * ratio;
  mlsize_t bound = share > heap_cycle_floor ? share : heap_cycle_floor;
  mlsize_t chain = mem > cap / CHAIN_BUFFERS ? cap : CHAIN_BUFFERS * mem;
  return chain > bound ? chain : bound;
}

/* The memory a major cycle is due after, for a token of [mem] bytes of a
   device with [room] bytes left in its budget: the share of the room the
   collector applies to its heap, so that the garbage floating in the
   device's memory stays a share of what the device could still allocate.
   Memory the host shares, of which [live] bytes are live outside its
   device's cache ([live] < 0 otherwise), is the program's own: there the
   bound is the program's ([program_bound]) where the room's share is more,
   since a share of a large room could leave gigabytes of garbage in the
   host's memory. The program's floor matters for a small heap: on fudge, a
   data-parallel step over 16 software devices, which drops their results
   each call, ran a major cycle every three to six calls without it and 31%
   more instructions a call. Its buffers are of [chained] bytes: a token
   passes its own, and the ceiling 0, as its amount leaves them out
   ([caml_rig_release_complete]). The bound
   is at least a page, since a bound of 0 would mean the heap's, and at least
   the minor heap's bytes for a token the minor heap may hold, whose memory
   paces minor collections too: a device nearly full would otherwise run
   them once per few small buffers. Host buffers take neither
   ([heap_bigarray]): the room caps only the buffers their bound holds, and
   the minor heap's would only loosen it. */
static mlsize_t pace(mlsize_t mem, mlsize_t chained, mlsize_t room,
                     intnat live) {
  mlsize_t max = room_share(room);
  if (live >= 0) {
    mlsize_t program = program_bound(chained, (mlsize_t)live, max);
    if (program < max) max = program;
  }
  mlsize_t floor = (mlsize_t)rig_page_bytes();
  if (max < floor) max = floor;
  if (mem <= atomic_load_explicit(&caml_custom_minor_max_bsz,
                                  memory_order_relaxed)) {
    mlsize_t minor = Bsize_wsize(Caml_state->minor_heap_wsz);
    if (max < minor) max = minor;
  }
  return max;
}

/* The cycles a buffer's bytes bring at birth when it starts young
   ("Pacing the collector"): one per this many bounds of them. */
#define YOUNG_SHARE 8

/* The bytes [*mem] and bound [*max] that the custom block of a buffer of
   [*mem] bytes states so that it starts in the minor heap at any size
   ("Pacing the collector"). The runtime only ever keeps a block of
   [custom_minor_max_size] bytes young and paces by the ratio of the two
   numbers alone, so a larger buffer states that many bytes of a bound in
   proportion, its share kept below one. When the domain's young shares would
   pass one with it, summed as the runtime sums them, the minor collection
   runs here, before the block exists, and the runtime never asks for one
   after it. The eighth of a cycle at birth is charged here too, so that a
   collection the charge requests cannot promote the block. The collection
   runs no OCaml code, and a caller holds every value it uses after this as a
   root, as across any allocation. */
static void start_young(mlsize_t *mem, mlsize_t *max) {
  uintnat young =
      atomic_load_explicit(&caml_custom_minor_max_bsz, memory_order_relaxed);
  if (*mem <= young || young == 0) return;
  mlsize_t stated = (mlsize_t)((double)*max / (double)*mem * (double)young);
  /* A buffer at or past the bound states a share below one, so that the
     runtime, which asks for a collection once the shares pass one, never
     asks after this birth. A bound of [young + 1] bytes is the least that
     gives such a share: the buffer still fills the minor bound alone, and
     the next large buffer's birth runs the collection first. */
  if (stated <= young) stated = young + 1;
  if (Caml_state->extra_heap_resources_minor + (double)young / (double)stated >
      1.0)
    caml_minor_collection();
  caml_adjust_gc_speed(*mem, YOUNG_SHARE * *max);
  *max = stated;
  *mem = young;
}

/* Sees whether a major cycle ended since the last look of any domain
   ([slice_end]). */
static void see_cycles(void);

/* What [Gc.major] runs, which the runtime declares only to itself, as OCaml
   5.5 declares it. [caml_finish_major_cycle] completes a major cycle with
   every domain, from the state the collector is in, and returns once the
   number of cycles completed passes the one it read on entry.
   [caml_reset_major_pacing] then drops the work the slices owe, which a
   stalled collector has piled up and every domain would otherwise pay
   after the cycle. */
#if OCAML_VERSION_MAJOR != 5 || OCAML_VERSION_MINOR != 5
#error "rig declares the runtime's major cycle functions as OCaml 5.5 does"
#endif
CAMLextern void caml_finish_major_cycle(int force_compaction);
CAMLextern void caml_reset_major_pacing(bool add_overhead);

/* The ceiling's multiple ([memory.ml]'s "The ceiling"), which
   [caml_rig_heap_init] sets first, and the allocations that completed or
   joined a major cycle for it. */
static LINED(_Atomic intnat) ceiling_k;
static LINED(_Atomic intnat) ceiling_count;

value caml_rig_ceiling_set(value v_k) {
  atomic_store_explicit(&ceiling_k.v, Long_val(v_k), memory_order_relaxed);
  return Val_unit;
}

value caml_rig_ceiling_cycles(value unit) {
  (void)unit;
  return Val_long(atomic_load_explicit(&ceiling_count.v, memory_order_relaxed));
}

/* Completes a major cycle, stopping every domain, if the [debt] bytes of
   buffers made since a cycle last ended and not yet collected reach the
   ceiling's multiple of [amount].

   Nothing between the check and the cycle polls, so no cycle ends between
   them: a domain that finds another's cycle running joins it, and the
   runtime ends both at the same count. The cycle runs no finaliser, signal
   handler or memprof callback; each domain runs its own at its next poll,
   as after any cycle, so the caller waits on no other thread's.

   What keeps it sound: its callers' externals are never [[@@noalloc]], and
   they hold no value across it but as a root, as the cycle empties the
   minor heaps and moves what they hold. rig's C finalisers run in this
   cycle's sweep and take the heap cache's lock, so a caller holds no lock
   of rig's C, and none is held or spun on across a poll. It is never called
   from inside the collector: only from OCaml, by an allocation. */
static void ceiling_complete(intnat debt, mlsize_t amount) {
  mlsize_t k =
      (mlsize_t)atomic_load_explicit(&ceiling_k.v, memory_order_relaxed);
  if (debt <= 0 || (mlsize_t)debt / k < amount) return;
  caml_finish_major_cycle(0);
  caml_reset_major_pacing(false);
  atomic_fetch_add_explicit(&ceiling_count.v, 1, memory_order_relaxed);
}

/* Completes a major cycle before a token of [v_mem] bytes on [v_list] if the
   list's tokens made since its last look and not yet collected reach the
   ceiling: its multiple of the larger of [v_mem] and the bound such a token
   paces by ([pace], with [v_room] and the live bytes [v_live]), less the
   buffers that bound holds ([ceiling_complete]). The ceiling bounds a stalled
   collector, which those buffers do nothing for, and counted they would
   triple the garbage it allows. A buffer that dies young leaves the debt at
   the minor collection that returns it, so the young buffers the pace lets
   build up between minor collections never bring the cycle. [v_live] is of
   live bytes a marking confirmed ([memory.ml]'s [try_token]): counted, the
   garbage the ceiling lets through would raise the amount with itself. A
   look here that a cycle's end moves starts the debt again at zero. */
value caml_rig_release_complete(value v_list, value v_mem, value v_room,
                                value v_live) {
  struct release_list *l = (struct release_list *)Long_val(v_list);
  see_cycles();
  look(l);
  mlsize_t mem = (mlsize_t)Long_val(v_mem);
  mlsize_t bound = pace(mem, 0, (mlsize_t)Long_val(v_room), Long_val(v_live));
  if (bound < mem) bound = mem;
  uintnat seen = atomic_load_explicit(&l->seen, memory_order_relaxed);
  ceiling_complete(
      atomic_load_explicit(&l->born[seen % 3], memory_order_relaxed), bound);
  return Val_unit;
}

/* A token that puts [v_record] on the list [v_list] once it is collected,
   and paces the collector by the [v_mem] bytes it holds, out of [v_room] its
   device has left, with [v_live] for memory the host shares ([pace]); or
   [()] if the list is closed. The node is made here, so that the finaliser
   allocates nothing. */
value caml_rig_token(value v_list, value v_record, value v_mem,
                             value v_room, value v_live) {
  CAMLparam5(v_list, v_record, v_mem, v_room, v_live);
  CAMLlocal1(v);
  mlsize_t mem = (mlsize_t)Long_val(v_mem);
  struct release_list *l = (struct release_list *)Long_val(v_list);
  mlsize_t stated = mem;
  mlsize_t max =
      pace(mem, mem, (mlsize_t)Long_val(v_room), Long_val(v_live));
  start_young(&stated, &max);
  /* What may raise comes first, so a raise leaves the count as it was. */
  v = caml_alloc_custom(&token_ops, sizeof(struct token), stated, max);
  struct token *t = Data_custom_val(v);
  atomic_init(&t->list, NULL);
  t->node = NULL;
  t->mem = 0;
  t->seen = 0;
  struct release_node *n = malloc(sizeof *n);
  if (n == NULL) caml_raise_out_of_memory();
  atomic_fetch_add(&l->count, 1);
  if (atomic_load(&l->closed)) {
    atomic_fetch_sub(&l->count, 1);
    free(n);
    CAMLreturn(Val_unit);
  }
  n->next = NULL;
  n->record = v_record;
  caml_register_generational_global_root(&n->record);
  t->node = n;
  t->mem = (intnat)mem;
  t->seen = atomic_load_explicit(&l->seen, memory_order_relaxed);
  atomic_fetch_add_explicit(&l->born[t->seen % 3], t->mem,
                            memory_order_relaxed);
  atomic_store_explicit(&t->list, l, memory_order_relaxed);
  CAMLreturn(v);
}

/* Puts the record of the token [v_t] on its list now, as its collection
   would, which then does nothing; [()] is no token. Of several links of
   [v_t], on any domains, the first links it. */
value caml_rig_token_link(value v_t) {
  if (Is_block(v_t)) token_link(Data_custom_val(v_t));
  return Val_unit;
}

/* The node at the front of the hand of the list [v_list], taking the list
   into the hand when it is empty, or 0 for none. Under the device's lock. */
value caml_rig_release_front(value v_list) {
  struct release_list *rl = (struct release_list *)Long_val(v_list);
  struct release_node *n =
      atomic_load_explicit(&rl->hand, memory_order_relaxed);
  if (n == NULL) {
    n = atomic_exchange_explicit(&rl->head, NULL, memory_order_acquire);
    atomic_store_explicit(&rl->hand, n, memory_order_relaxed);
  }
  return Val_long((intnat)n);
}

/* The record of the node [v_n]. */
value caml_rig_node_record(value v_n) {
  return ((struct release_node *)Long_val(v_n))->record;
}

/* Frees the node at the front of the hand of the list [v_list], whose
   record was routed, and counts it routed. Under the device's lock. */
value caml_rig_release_pop(value v_list) {
  struct release_list *rl = (struct release_list *)Long_val(v_list);
  struct release_node *n =
      atomic_load_explicit(&rl->hand, memory_order_relaxed);
  atomic_store_explicit(&rl->hand, n->next, memory_order_relaxed);
  caml_remove_generational_global_root(&n->record);
  free(n);
  atomic_fetch_sub_explicit(&rl->count, 1, memory_order_release);
  return Val_unit;
}

static int released_any(value v_list) {
  struct release_list *rl = (struct release_list *)Long_val(v_list);
  return atomic_load_explicit(&rl->head, memory_order_relaxed) != NULL ||
         atomic_load_explicit(&rl->hand, memory_order_relaxed) != NULL;
}

value caml_rig_released_any(value v_list) {
  return Val_bool(released_any(v_list));
}

/* Whether the list [v_holds] or [v_list] holds records, or [ended_linked]
   is set: by a token linked onto the list of a device whose stop returned,
   at each stop and fork, and by a rearm. What a drain of [v_list]'s device
   reads in C, in one call. It only reads, so the drain that follows takes
   the records and clears [ended_linked]. */
value caml_rig_lists_due(value v_holds, value v_list) {
  return Val_bool(released_any(v_holds) || released_any(v_list) ||
                  atomic_load_explicit(&ended_linked.v, memory_order_relaxed));
}

/* The host's heap

   The bytes of the host's heap that live buffers hold. A buffer reserves its
   bytes against the host's budget, and the finaliser of the last bigarray
   over its bytes, its own or an array over it, returns them
   ([heap_finalize]). */
static LINED(_Atomic intnat) heap_bytes;

/* The bytes of [heap_bytes] whose memory is made: a reservation counts in it
   once its buffer's array or a device's pinned memory is made
   ([heap_add_made]), never if the C library or the driver refuses it. A
   refused reservation holds its bytes through the out-of-memory ladder,
   whose collections end cycles, so what live memory held at a cycle's end
   and at its peak is read here. */
static LINED(_Atomic intnat) heap_made;

/* The bytes of [heap_made] of memory other than a buffer's array, such as a
   device's pinned memory ([caml_rig_heap_made]). It has no birth cycle, so
   the ceiling's debt leaves it out ([heap_tally]); its device's counts it. */
static LINED(_Atomic intnat) heap_pinned;

/* The most bytes buffers held at once in the running major cycle, from what
   they held as it began, and in the cycle before it. */
static LINED(_Atomic intnat) heap_peak;
static LINED(_Atomic intnat) heap_peak_before;

/* Counts [n] reserved bytes as made, and raises the peak to what made
   memory holds with them. */
static void heap_add_made(intnat n) {
  intnat held =
      atomic_fetch_add_explicit(&heap_made.v, n, memory_order_relaxed) + n;
  intnat peak = atomic_load_explicit(&heap_peak.v, memory_order_relaxed);
  while (held > peak &&
         !atomic_compare_exchange_weak_explicit(&heap_peak.v, &peak, held,
                                                memory_order_relaxed,
                                                memory_order_relaxed)) {
  }
}

/* [v_n] reserved bytes of memory other than a buffer's bigarray, made, such
   as a device's pinned memory. */
value caml_rig_heap_made(value v_n) {
  atomic_fetch_add_explicit(&heap_pinned.v, Long_val(v_n),
                            memory_order_relaxed);
  heap_add_made(Long_val(v_n));
  return Val_unit;
}

/* Gives back [v_n] reserved bytes whose memory was refused. */
value caml_rig_heap_refuse(value v_n) {
  atomic_fetch_sub_explicit(&heap_bytes.v, Long_val(v_n), memory_order_relaxed);
  return Val_unit;
}

static void heap_drop_all(void);
static intnat heap_kept(void);

/* A reservation counts the buffers kept for reuse (below) against the
   budget too, and gives them back when they are what stands in its way. */
value caml_rig_heap_reserve(value v_n, value v_budget) {
  intnat n = Long_val(v_n), budget = Long_val(v_budget);
  intnat held = atomic_load_explicit(&heap_bytes.v, memory_order_relaxed);
  do {
    if (n > budget - held - heap_kept()) {
      if (heap_kept() == 0 || n > budget - held) return Val_false;
      heap_drop_all();
    }
  } while (!atomic_compare_exchange_weak_explicit(
      &heap_bytes.v, &held, held + n, memory_order_relaxed,
      memory_order_relaxed));
  return Val_true;
}

/* The bytes the collector has returned, ever, of buffers made before the
   last major cycle ended, and the number of major cycles seen ended (see
   [slice_end]). A buffer's block holds the cycles seen ended when it was
   made: a buffer made and dropped within one cycle was never held live. */
static LINED(_Atomic intnat) heap_collected;

/* The bytes of [heap_collected] of buffers made before the cycle before the
   last ended ([cycle_ended]'s [heap_confirmed]). */
static LINED(_Atomic intnat) heap_collected_old;

/* Pacing the collector

   The runtime paces major cycles by the memory custom blocks hold outside
   the heap: a block of [mem] bytes against a bound [max] adds [mem / max]
   of a cycle's work, at most a whole cycle, and that work is marking and
   sweeping the major heap (OCaml's runtime/memory.c, caml_adjust_gc_speed,
   and runtime/major_gc.c). The runtime estimates it from the heap's size, as
   if [space_overhead] said its live share, while a cycle does the work of
   its live blocks only, so a heap of less live data ends more cycles per
   bound. Its own bound, [caml_custom_get_max_major], is [custom_major_ratio]
   / 150 of the heap's bytes, 29% by default, so that floating garbage stays
   a share of what the heap holds. A program whose memory is mostly buffers
   would then collect once per buffer as large as that share of its small
   heap, and mark the whole heap each time. The share is taken here of the
   program's whole memory instead: the major heap and the bytes buffers hold
   live, so the garbage floating outside the heap stays the same share of
   what the program holds. The live term matters
   where a program keeps its weights live and churns results: an Adam step
   of a 2048-wide MLP on the M1 Max ran 22 cycles over kaun's
   pointer-dense heap without it, against 8, and 7% slower.

   A program whose heap and live buffers are both small still has a share
   far below one result, and results that reach the major heap would run a
   cycle each. A cycle is due instead after at least half the last-level
   cache ([heap_cycle_floor]): the results dropped over two cycles, which the
   cache below hands out again in turn, then fit in the last level. Results
   larger than about a quarter of the last level still rotate past it: four
   8 MiB results rotate through fudge's 24 MiB L3 where three did before.

   The bytes held live are those held at the end of a major cycle that the
   next cycle did not collect. A cycle frees the garbage the previous cycle
   found, and the blocks it allocates survive it. Minor collections also free
   buffers that died young, made after the previous cycle ended, which it
   never held: only the buffers made before it ended count as collected.

   A buffer starts in the minor heap whatever its size, a host buffer and a
   device's buffer alike ([start_young]). The runtime keeps young a custom
   block of at most [custom_minor_max_size] bytes and allocates a larger one
   in the major heap, so a dropped large buffer would wait for a major cycle,
   whose work is marking the heap: at the default ratio, 3.4 bytes of heap per
   byte of buffer, however large the heap. Results die young, so a dropped one
   returns at the next minor collection instead. One that survives counts in
   the major pace at promotion, at most a whole cycle. Results held across a
   minor collection, such as one operation's several columns, still wait for a
   cycle.

   The young buffers' shares of the bound bring a minor collection once they
   would pass one, and it runs before the buffer that would pass them, as the
   minor heap collects before a block that does not fit. The runtime asks for
   its collection after that block is made, and the collection then finds the
   new buffer live and promotes it with its whole share: every second result
   near the bound, and every result past it, would reach the major heap. So a
   buffer's share stays below one, and a buffer counts in the major pace only
   once a collection that its own birth did not bring finds it live. A minor
   collection stops every domain: results past the bound bring one at each
   result after a domain's first since the last.

   A loop that replaces its result keeps each result until the next of its
   size is made, so the minor collection that a birth brings finds the last
   result live and promotes it. With results near the bound, a collection
   comes at each birth and every result counts in the major pace, nearly a
   cycle each. So the program's bound holds at least three buffers of the
   size being made ([CHAIN_BUFFERS]): a kept result is then promoted at most
   once every three births, beside the two minor collections each major cycle
   runs, at its start and as it begins marking. On the M1 Max, a chain of
   8 MiB results beside 2M words of heap ran 0.11 major cycles a result with
   the floor and 0.72 without, where results born in the major heap ran 0.36.
   The floor binds only where a result is more than about a tenth of the
   program's memory, and there dropped results float up to 13 of them: three
   bounds of three results in the major heap, a bound in the minor heap, and
   one collected and not yet reused. A budget caps it, since the three
   buffers count only up to the share of the room it has left. The host's
   budget and a software device's start at no limit ([Rig.set_budget]).

   Only a major cycle returns a buffer dropped from the major heap, refreshes
   [heap_live] and trims what is kept for reuse. If only survivors brought
   cycles, a program whose results all die young would run none, and a large
   buffer it dropped earlier would stay out of the C library indefinitely. So
   the bytes of a young buffer over [custom_minor_max_size] also count at
   birth, a share of one eighth of the bound ([YOUNG_SHARE]): a cycle per
   eight bounds of churn, an eighth of the marking of a block that starts in
   the major heap, about what writing a result's bytes costs. */

static LINED(_Atomic intnat) heap_live;
static LINED(_Atomic intnat) held_at_cycle;
static LINED(_Atomic intnat) collected_at_cycle;

/* The ceiling's live bytes: what host buffers held at the end of the cycle
   before last that no cycle has returned since. A buffer dropped before
   that end is returned by the last cycle's sweep at the latest, so these are
   bytes a marking found live; [heap_live] also counts the garbage the last
   cycle found and has not swept, which under a stall is the garbage the
   ceiling lets through. From the last end's [heap_live], unclamped, and
   [heap_collected_old] then. */
static LINED(_Atomic intnat) heap_confirmed;
static LINED(_Atomic intnat) live_at_cycle;
static LINED(_Atomic intnat) collected_old_at_cycle;

/* A count that a host buffer's birth raises by its bytes and its return
   lowers by them only if the buffer was made since the last cycle ended:
   [heap_made] less [heap_pinned], plus [heap_collected], to which an older
   buffer's return moves its bytes. Its rise since the last cycle's end is
   the ceiling's debt ([heap_ceiling]). */
static intnat heap_tally(void) {
  return atomic_load_explicit(&heap_made.v, memory_order_relaxed) -
         atomic_load_explicit(&heap_pinned.v, memory_order_relaxed) +
         atomic_load_explicit(&heap_collected.v, memory_order_relaxed);
}

/* [heap_tally] at the last cycle's end. */
static LINED(_Atomic intnat) tally_at_cycle;

static size_t heap_cache_cap(void);
static void heap_trim(size_t cap);

/* Run once per major cycle, after it ends ([slice_end]). */
static void cycle_ended(void) {
  intnat held = atomic_load_explicit(&heap_made.v, memory_order_relaxed);
  intnat collected =
      atomic_load_explicit(&heap_collected.v, memory_order_relaxed);
  intnat old = atomic_load_explicit(&heap_collected_old.v, memory_order_relaxed);
  intnat live =
      atomic_exchange_explicit(&held_at_cycle.v, held, memory_order_relaxed) -
      (collected - atomic_exchange_explicit(&collected_at_cycle.v, collected,
                                            memory_order_relaxed));
  intnat confirmed =
      atomic_exchange_explicit(&live_at_cycle.v, live, memory_order_relaxed) -
      (old - atomic_exchange_explicit(&collected_old_at_cycle.v, old,
                                      memory_order_relaxed));
  atomic_store_explicit(&heap_live.v, live > 0 ? live : 0,
                        memory_order_relaxed);
  atomic_store_explicit(&heap_confirmed.v, confirmed > 0 ? confirmed : 0,
                        memory_order_relaxed);
  atomic_store_explicit(&tally_at_cycle.v, heap_tally(), memory_order_relaxed);
  heap_trim(heap_cache_cap());
  atomic_store_explicit(
      &heap_peak_before.v,
      atomic_exchange_explicit(&heap_peak.v, held, memory_order_relaxed),
      memory_order_relaxed);
}

/* The end of each major slice, in whichever domain runs it, sees whether a
   major cycle ended since it last looked, and runs [cycle_ended] once if so.
   It runs C only, and the cache's lock it takes is never held across a poll
   point. */
/* The number of major cycles ended, which the runtime declares only to
   itself. */
CAMLextern uintnat caml_major_cycles_completed;

/* The hook each of rig's replaced, which it calls after its own work. A
   hook may run on another domain as soon as it is installed, so its
   predecessor is stored before ([chain]). */
static _Atomic caml_timing_hook previous_slice_end;

/* Calls the hook [previous] holds, if any. */
static void call_previous(_Atomic caml_timing_hook *previous) {
  caml_timing_hook h = atomic_load(previous);
  if (h != NULL) h();
}

/* Installs [mine] in [hook], with the hook it replaces in [previous], stored
   before [mine] is installed. */
static void chain(_Atomic caml_timing_hook *hook,
                  _Atomic caml_timing_hook *previous, caml_timing_hook mine) {
  caml_timing_hook old = atomic_load(hook);
  do atomic_store(previous, old);
  while (!atomic_compare_exchange_weak(hook, &old, mine));
}

static void see_cycles(void) {
  uintnat ended = caml_major_cycles_completed;
  uintnat seen = atomic_load_explicit(&cycles_seen.v, memory_order_relaxed);
  if (ended != seen &&
      atomic_compare_exchange_strong_explicit(&cycles_seen.v, &seen, ended,
                                              memory_order_relaxed,
                                              memory_order_relaxed))
    cycle_ended();
}

static void slice_end(void) {
  see_cycles();
  call_previous(&previous_slice_end);
}

/* The major cycles ended so far: the clock of the epochs after which a
   device's cache returns what no allocation took ([memory.ml]). */
value caml_rig_cycles(value unit) {
  (void)unit;
  return Val_long((intnat)caml_major_cycles_completed);
}

/* The values that rig let go of and that may hold memory the collector
   returns, and the runs of finalisers, so far, on any domain. What either
   lets go of may become unreachable after a collection began, which then
   misses it, so the out-of-memory ladder collects again only once this
   count changed. A batch of finalisers counts as it begins and as it ends:
   the end comes after what the batch let go of, and a finaliser that raises
   skips it, which the begin covers. */
static LINED(_Atomic uintnat) let_go_count;

static _Atomic caml_timing_hook previous_finalise_begin;
static _Atomic caml_timing_hook previous_finalise_end;

static void finalise_begin(void) {
  atomic_fetch_add(&let_go_count.v, 1);
  call_previous(&previous_finalise_begin);
}

static void finalise_end(void) {
  atomic_fetch_add(&let_go_count.v, 1);
  call_previous(&previous_finalise_end);
}

value caml_rig_let_go(value unit) {
  (void)unit;
  atomic_fetch_add(&let_go_count.v, 1);
  return Val_unit;
}

value caml_rig_let_go_count(value unit) {
  (void)unit;
  return Val_long(atomic_load(&let_go_count.v));
}

/* The bytes of the host's last-level cache for pacing, at least
   HEAP_LLC_LEAST. 8 MiB is below the last level of every host rig is tested
   on, and stands for the hosts that report none and for those that report
   less than they have, as Apple's and Arm servers' system caches go
   unreported: a floor below the caches errs toward warm results. */
#define HEAP_LLC_LEAST ((size_t)8 << 20)

#if defined(__APPLE__)
/* The value of the sysctl [name], of 4 or 8 bytes, or 0. */
static size_t sysctl_bytes(const char *name) {
  union {
    int32_t i32;
    int64_t i64;
  } v = {0};
  size_t size = sizeof v;
  if (sysctlbyname(name, &v, &size, NULL, 0) != 0) return 0;
  if (size == sizeof v.i32) return v.i32 > 0 ? (size_t)v.i32 : 0;
  if (size == sizeof v.i64) return v.i64 > 0 ? (size_t)v.i64 : 0;
  return 0;
}
#endif

/* The bytes of the largest cache of the host's processor as the system
   states it, or 0 where it states none. On Linux, the largest of CPU 0's
   caches (sysfs-devices-system-cpu, cache/indexN/size). On Windows, the
   largest cache GetLogicalProcessorInformationEx reports (RelationCache). On
   macOS, the L3 (hw.l3cachesize) where there is one, as on Intel Macs, else
   the performance cores' L2 (hw.perflevel0.l2cachesize): 12 MiB on the M1
   Max, whose 48 MB system cache macOS does not report. [Rig.cache_bytes]
   of the host and of a software device is this value. On other systems, such
   as FreeBSD, 0. */
static size_t host_cache_bytes(void) {
  size_t most = 0;
#if defined(__APPLE__)
  most = sysctl_bytes("hw.l3cachesize");
  if (most == 0) most = sysctl_bytes("hw.perflevel0.l2cachesize");
#elif defined(__linux__)
  for (int i = 0;; i++) {
    char name[64];
    int at = snprintf(name, sizeof name,
                      "/sys/devices/system/cpu/cpu0/cache/index%d", i);
    if (access(name, F_OK) != 0) break;
    /* An index whose size the firmware does not describe, as on some arm64
       machines, has no size file: the next may have one. */
    snprintf(name + at, sizeof name - at, "/size");
    FILE *f = fopen(name, "r");
    if (f == NULL) continue;
    unsigned long n = 0;
    char unit = 'K';
    int read = fscanf(f, "%lu%c", &n, &unit);
    fclose(f);
    if (read < 1) continue;
    size_t bytes = (size_t)n << (unit == 'M' ? 20 : unit == 'K' ? 10 : 0);
    if (bytes > most) most = bytes;
  }
#elif defined(_WIN32)
  /* The caches' records: a first call sizes them, a second fills them. */
  DWORD len = 0;
  GetLogicalProcessorInformationEx(RelationCache, NULL, &len);
  char *records = len > 0 ? malloc(len) : NULL;
  if (records != NULL &&
      GetLogicalProcessorInformationEx(
          RelationCache, (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)records,
          &len)) {
    for (DWORD at = 0; at < len;) {
      PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX r =
          (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)(records + at);
      if (r->Relationship == RelationCache && r->Cache.CacheSize > most)
        most = r->Cache.CacheSize;
      at += r->Size;
    }
  }
  free(records);
#endif
  return most;
}

static size_t heap_llc_bytes(void) {
  size_t most = host_cache_bytes();
  return most > HEAP_LLC_LEAST ? most : HEAP_LLC_LEAST;
}

value caml_rig_host_cache_bytes(value v_unit) {
  (void)v_unit;
  return Val_long((intnat)host_cache_bytes());
}

/* The memory a major cycle is due after for host buffers of [mem] bytes: the
   program's bound over the bytes buffers hold live, its buffers up to
   [cap]. */
static mlsize_t heap_cycle_bytes(mlsize_t mem, mlsize_t cap) {
  return program_bound(
      mem, (mlsize_t)atomic_load_explicit(&heap_live.v, memory_order_relaxed),
      cap);
}

/* Reusing freed buffers

   A buffer's memory goes back to the C library when the collector frees it,
   and the library may return it to the system, so the next buffer of that
   size faults its pages in again. Freed buffers are kept instead, each under
   its exact size, and the next allocation of that size takes the one freed
   last. They are kept while they and the live buffers hold no more than the
   buffers alone held at once in the running major cycle and the one before
   ([heap_peak]), so the cache never raises the program's peak over them, or
   while they hold at most [HEAP_CACHE_FLOOR]. Past it the least recently
   freed go back to the library, as they do when a cycle ends, before the
   next one starts its peak; an allocation that fails gives them all back
   before trying again. A cycle's pace ([heap_cycle_bytes]) would be too low
   a bound: buffers made while a cycle runs survive it, so a cycle collects
   more than it was due after. A kept buffer holds its links in its
   first bytes: in the list of the cache, newest first, and in its size's
   bucket, so a take walks the buffers of its bucket only. A spin lock
   guards both, held for a few pointer writes and one bucket's walk. */

#define HEAP_CACHE_FLOOR ((size_t)32 << 20)
#define HEAP_BUCKETS 256

struct heap_entry {
  struct heap_entry *newer, *older; /* the cache, newest first */
  struct heap_entry *next, *prev;   /* its size's bucket, newest first */
  size_t n;
};

/* The lock and what it guards, on lines of their own, as LINED. */
static struct {
  _Alignas(RIG_LINE_BYTES) atomic_flag lock;
  struct heap_entry *newest, *oldest;
  struct heap_entry *bucket[HEAP_BUCKETS];
} heap_cache = {.lock = ATOMIC_FLAG_INIT};

/* The bytes the cache holds, written under its lock and read without it at
   each reservation ([heap_kept]), apart from the lock that a spin writes. */
static LINED(_Atomic size_t) heap_cached;

/* The bucket of buffers of [n] bytes: a multiplicative hash of their pages
   (buffers kept are 64 KiB or more). */
static struct heap_entry **bucket_of(size_t n) {
  uint64_t h = (uint64_t)(n / 4096) * UINT64_C(0x9E3779B97F4A7C15);
  return &heap_cache.bucket[h >> 56];
}

static void heap_cache_acquire(void) {
  while (atomic_flag_test_and_set_explicit(&heap_cache.lock,
                                           memory_order_acquire)) {
  }
}

static void heap_cache_release(void) {
  atomic_flag_clear_explicit(&heap_cache.lock, memory_order_release);
}

static void heap_unlink(struct heap_entry *e) {
  if (e->newer) e->newer->older = e->older;
  else heap_cache.newest = e->older;
  if (e->older) e->older->newer = e->newer;
  else heap_cache.oldest = e->newer;
  if (e->prev) e->prev->next = e->next;
  else *bucket_of(e->n) = e->next;
  if (e->next) e->next->prev = e->prev;
  heap_cached.v -= e->n;
}

static size_t heap_cache_cap(void) {
  intnat peak = atomic_load_explicit(&heap_peak.v, memory_order_relaxed);
  intnat before =
      atomic_load_explicit(&heap_peak_before.v, memory_order_relaxed);
  intnat room = (peak > before ? peak : before) -
                atomic_load_explicit(&heap_bytes.v, memory_order_relaxed);
  return room < (intnat)HEAP_CACHE_FLOOR ? HEAP_CACHE_FLOOR : (size_t)room;
}

/* Unlinks the least recently kept buffers until the cache holds at most
   [cap] bytes, and is them, linked by [older]. The lock is held. */
static struct heap_entry *heap_over(size_t cap) {
  struct heap_entry *dropped = NULL;
  while (heap_cached.v > cap) {
    struct heap_entry *old = heap_cache.oldest;
    heap_unlink(old);
    old->older = dropped;
    dropped = old;
  }
  return dropped;
}

static void heap_free_list(struct heap_entry *e) {
  while (e) {
    struct heap_entry *next = e->older;
    free(e);
    e = next;
  }
}

static void heap_keep(void *data, size_t n) {
  size_t cap = heap_cache_cap();
  struct heap_entry *e = data;
  heap_cache_acquire();
  e->n = n;
  e->older = heap_cache.newest;
  e->newer = NULL;
  if (heap_cache.newest) heap_cache.newest->newer = e;
  else heap_cache.oldest = e;
  heap_cache.newest = e;
  struct heap_entry **b = bucket_of(n);
  e->next = *b;
  e->prev = NULL;
  if (*b) (*b)->prev = e;
  *b = e;
  heap_cached.v += n;
  struct heap_entry *dropped = heap_over(cap);
  heap_cache_release();
  heap_free_list(dropped);
}

/* Gives back what the cache holds beyond [cap], oldest first: run as a major
   cycle ends with what the cache may keep now, so a program that stops
   freeing buffers does not keep the share of a working set it dropped. */
static void heap_trim(size_t cap) {
  heap_cache_acquire();
  struct heap_entry *dropped = heap_over(cap);
  heap_cache_release();
  heap_free_list(dropped);
}

static void *heap_take(size_t n) {
  heap_cache_acquire();
  struct heap_entry *e = *bucket_of(n);
  while (e && e->n != n) e = e->next;
  if (e) heap_unlink(e);
  heap_cache_release();
  return e;
}

static intnat heap_kept(void) {
  return (intnat)atomic_load_explicit(&heap_cached.v, memory_order_relaxed);
}

static void heap_drop_all(void) {
  heap_cache_acquire();
  struct heap_entry *e = heap_cache.newest;
  heap_cache.newest = heap_cache.oldest = NULL;
  memset(heap_cache.bucket, 0, sizeof heap_cache.bucket);
  heap_cached.v = 0;
  heap_cache_release();
  heap_free_list(e);
}

/* Gives back [v_n] bytes a reservation took ([caml_rig_heap_reserve]) for
   memory other than a buffer's bigarray, such as a device's pinned memory,
   once that memory is freed. */
value caml_rig_heap_release(value v_n) {
  atomic_fetch_sub_explicit(&heap_bytes.v, Long_val(v_n), memory_order_relaxed);
  atomic_fetch_sub_explicit(&heap_made.v, Long_val(v_n), memory_order_relaxed);
  atomic_fetch_sub_explicit(&heap_pinned.v, Long_val(v_n),
                            memory_order_relaxed);
  return Val_unit;
}

/* The bytes host buffers hold reserved against the host's budget:
   Rig.allocated of the host. */
intnat rig_heap_held(void) {
  return atomic_load_explicit(&heap_bytes.v, memory_order_relaxed);
}

value caml_rig_heap_held(value unit) {
  (void)unit;
  return Val_long(rig_heap_held());
}

/* The bytes host buffers held live at the last major cycle, by which host
   buffers pace the collector ([heap_cycle_bytes]). */
value caml_rig_heap_live(value unit) {
  (void)unit;
  return Val_long(atomic_load_explicit(&heap_live.v, memory_order_relaxed));
}

/* The bytes host buffers held at the end of the cycle before last that no
   cycle has returned since, by which the ceiling measures its amount
   ([heap_ceiling]). */
value caml_rig_heap_confirmed(value unit) {
  (void)unit;
  return Val_long(
      atomic_load_explicit(&heap_confirmed.v, memory_order_relaxed));
}

/* Gives back kept buffers until they fit in [v_budget] beside the bytes
   host buffers hold. */
value caml_rig_heap_trim(value v_budget) {
  intnat room = Long_val(v_budget) -
                atomic_load_explicit(&heap_bytes.v, memory_order_relaxed);
  heap_trim(room > 0 ? (size_t)room : 0);
  return Val_unit;
}

value caml_rig_heap_drop(value unit) {
  (void)unit;
  heap_drop_all();
  return Val_unit;
}

/* The runtime's operations of bigarrays, which it exports but declares only
   to itself. A buffer's bigarray is one block made here with the runtime's
   operations but its finaliser. After the array's one dimension the block
   holds one word ([heap_mark]): the cycles seen ended when it was made, and
   how many bytes before the array's first byte the bytes were allocated.
   The runtime gives every array it makes over another, a sub, a slice, a
   reshape, the other's operations and marks it a subarray. Such arrays
   share a proxy, made at the first ([ensure_proxy]), that names the
   allocation and holds its reservation. The last array over the
   allocation, whichever it is, returns the reservation and keeps or frees
   the bytes: an array that [Buffer.export] made holds the memory, so its
   bytes count in the host's while it is reachable. */
CAMLextern const struct custom_operations caml_ba_ops;

#define HEAP_BLOCK_BYTES (SIZEOF_BA_ARRAY + 2 * sizeof(intnat))

/* The bits of the mark that hold the offset of the bytes from where they
   were allocated, below the cycles. The offset is under the alignment:
   112 at most for a line, under a page on Windows, whose pages are 4 KiB,
   and 0 for a page elsewhere ([heap_size]). The 48 bits above it count
   2^48 major cycles before they wrap: 8.9 years at one cycle a
   microsecond, faster than any major cycle runs. */
#define HEAP_OFFSET_BITS 16
#define HEAP_OFFSET_MASK (((uintnat)1 << HEAP_OFFSET_BITS) - 1)

static struct custom_operations heap_ops;

static uintnat *heap_mark(struct caml_ba_array *b) {
  return (uintnat *)&b->dim[1];
}

/* Where [b]'s bytes were allocated, which [free] and [heap_keep] take. */
static void *heap_base(struct caml_ba_array *b) {
  return (char *)b->data - (*heap_mark(b) & HEAP_OFFSET_MASK);
}

/* Buffers from this size start on a page, and the heap keeps them. */
static size_t heap_kept_from;

/* The page, which [caml_rig_heap_init] reads once. */
static size_t heap_page;

/* The alignment every host's [malloc] gives a request of at least as many
   bytes. A smaller request may start on less: FreeBSD's jemalloc packs those
   of 8 bytes or fewer in a size class of 8, so they start on 8. */
#define MALLOC_ALIGN 16

/* The bytes allocated for a buffer of [n] bytes starting on a multiple of
   [align]: [n] rounded up to whole words, which the buffer's memory runs on
   to (rig.mli's Order), and [align - MALLOC_ALIGN] more, to start on one,
   unless the C library aligns it: [malloc] to MALLOC_ALIGN, given at least
   MALLOC_ALIGN bytes, and [posix_memalign] to a page (heap_malloc). Windows
   aligns nothing that [free] releases. The caller keeps [n] a page below the
   largest [intnat] (Memory.host_buffer). */
static size_t heap_size(size_t n, size_t align) {
  size_t whole = (n + RIG_WORD_BYTES - 1) & ~(size_t)(RIG_WORD_BYTES - 1);
  if (whole == 0) return 0;
  if (align <= MALLOC_ALIGN) return whole < MALLOC_ALIGN ? MALLOC_ALIGN : whole;
#ifndef _WIN32
  if (align >= heap_page) return whole;
#endif
  return whole + align - MALLOC_ALIGN;
}

/* The alignment of a buffer of [n] bytes: a page from [heap_kept_from], so
   devices can map it; RIG_LINE_BYTES from that line, so that pieces of
   whole lines threads write apart share none; malloc's below, since a
   buffer under a line holds no two such pieces, and aligning a scalar added
   10 ns to a 180 ns add on fudge (Core Ultra 5 235). */
static size_t heap_align(size_t n) {
  if (n >= heap_kept_from) return heap_page;
  return n >= RIG_LINE_BYTES ? RIG_LINE_BYTES : 1;
}

/* The bytes a buffer of [n] bytes takes of the C library's memory, which
   its reservation and the collector's pacing count. */
static size_t heap_footprint(size_t n) { return heap_size(n, heap_align(n)); }

value caml_rig_heap_footprint(value v_n) {
  return Val_long(heap_footprint((size_t)Long_val(v_n)));
}

/* The size by which [heap_finalize] keeps or frees a buffer of [n] bytes
   made by [caml_rig_heap_bytes]: the bytes allocated for one that starts on
   a page, which it keeps, else [n], below [heap_kept_from]. */
static size_t heap_allocated(size_t n) {
  return n >= heap_kept_from ? heap_size(n, heap_page) : n;
}

/* The proxy of a buffer's arrays ([ensure_proxy]): the runtime's, which
   names the allocation, and the reservation that the last array returns. */
struct heap_proxy {
  struct caml_ba_proxy p;
  intnat footprint; /* the reservation's bytes */
  uintnat cycle;    /* the cycles seen ended when the buffer was made */
};

/* Returns the reservation of [f] bytes of a buffer made when [cycle]
   cycles were seen ended, and the [size] bytes at [base] allocated for it
   to the cache or the C library. */
static void heap_return(intnat f, uintnat cycle, void *base, size_t size) {
  uintnat seen = atomic_load_explicit(&cycles_seen.v, memory_order_relaxed);
  atomic_fetch_sub_explicit(&heap_bytes.v, f, memory_order_relaxed);
  atomic_fetch_sub_explicit(&heap_made.v, f, memory_order_relaxed);
  if (cycle < seen)
    atomic_fetch_add_explicit(&heap_collected.v, f, memory_order_relaxed);
  if (cycle + 1 < seen)
    atomic_fetch_add_explicit(&heap_collected_old.v, f, memory_order_relaxed);
  if (size >= heap_kept_from) heap_keep(base, size);
  else free(base);
}

/* Only the buffer's own array lacks a proxy: rig views it only through
   [caml_rig_bigarray_view], which gives it one first. */
static void heap_finalize(value v) {
  struct caml_ba_array *b = Caml_ba_array_val(v);
  struct caml_ba_proxy *p = b->proxy;
  if (p == NULL) {
    size_t n = (size_t)b->dim[0];
    heap_return((intnat)heap_footprint(n), *heap_mark(b) >> HEAP_OFFSET_BITS,
                heap_base(b), heap_allocated(n));
    return;
  }
  if (atomic_fetch_sub(&p->refcount, 1) != 1) return;
  struct heap_proxy *h = (struct heap_proxy *)p;
  intnat f = h->footprint;
  uintnat cycle = h->cycle;
  void *base = p->data;
  size_t size = p->size;
  free(h);
  heap_return(f, cycle, base, size);
}

/* Whether [caml_rig_heap_init] ran in this process. */
static _Atomic int heap_initialized;

/* Builds the operations and installs the slice and finaliser hooks as the
   library initializes, with the size from which buffers start on a page and
   the ceiling's multiple [v_k], which [ceiling_complete] divides by: set
   here, no allocation finds it 0. A process holds one copy of this file
   however many copies of rig's OCaml modules a toplevel loads, so a second
   call raises: installed twice, a hook would be its own predecessor and
   would call itself forever. An interactive toplevel goes on after the
   failure, holding the second copies of the modules initialized before it,
   so the message asks for a restart. */
value caml_rig_heap_init(value v_kept_from, value v_k) {
  if (atomic_exchange_explicit(&heap_initialized, 1, memory_order_relaxed))
    caml_failwith(
        "rig is already loaded in this process: a toplevel loads it once, by "
        "#require or by the #load directives of dune ocaml top, not both; "
        "restart the toplevel");
  heap_kept_from = (size_t)Long_val(v_kept_from);
  atomic_store_explicit(&ceiling_k.v, Long_val(v_k), memory_order_relaxed);
  heap_page = rig_page_bytes();
  heap_cycle_floor = heap_llc_bytes() / 2;
  heap_ops = caml_ba_ops;
  heap_ops.finalize = heap_finalize;
  chain(&caml_major_slice_end_hook, &previous_slice_end, slice_end);
  chain(&caml_finalise_begin_hook, &previous_finalise_begin, finalise_begin);
  chain(&caml_finalise_end_hook, &previous_finalise_end, finalise_end);
  return Val_unit;
}

/* Completes a major cycle before a host buffer of [f] bytes if the host
   buffers made since a cycle last ended and not yet collected reach the
   ceiling ([ceiling_complete]): its multiple of the larger of [f] and the
   program's bound over the bytes a marking found live, without the buffers
   that bound holds, as for a device's tokens ([caml_rig_release_complete]).
   Its caller holds no value and no lock. */
static void heap_ceiling(mlsize_t f) {
  see_cycles();
  mlsize_t amount = program_bound(
      0,
      (mlsize_t)atomic_load_explicit(&heap_confirmed.v, memory_order_relaxed),
      0);
  if (amount < f) amount = f;
  ceiling_complete(
      heap_tally() -
          atomic_load_explicit(&tally_at_cycle.v, memory_order_relaxed),
      amount);
}

/* The [n] bytes at [data], allocated from [base], as a [char] bigarray,
   which paces major cycles by the program's memory ([heap_cycle_bytes]),
   whatever its size, and minor collections by the same bound: the runtime
   takes one bound for both. The buffers that bound holds count up to the
   share of [room], what the host's budget has left. The block starts in the
   minor heap at any size ([start_young]), after a major cycle if the
   ceiling is reached ([heap_ceiling]). */
static value heap_bigarray(void *base, void *data, size_t n, mlsize_t room) {
  size_t f = heap_footprint(n);
  heap_ceiling(f);
  mlsize_t mem = f, max = heap_cycle_bytes(f, room_share(room));
  start_young(&mem, &max);
  value ba = caml_alloc_custom(&heap_ops, HEAP_BLOCK_BYTES, mem, max);
  struct caml_ba_array *b = Caml_ba_array_val(ba);
  b->data = data;
  b->num_dims = 1;
  b->flags = CAML_BA_CHAR | CAML_BA_C_LAYOUT | CAML_BA_MANAGED;
  b->proxy = NULL;
  b->dim[0] = (intnat)n;
  uintnat cycle = atomic_load_explicit(&cycles_seen.v, memory_order_relaxed);
  *heap_mark(b) =
      (cycle << HEAP_OFFSET_BITS) | (uintnat)((char *)data - (char *)base);
  heap_add_made((intnat)f);
  return ba;
}

/* The [heap_size] bytes of the C library for [n] bytes starting on a
   multiple of [align], or NULL; [*base] is what [free] takes. A page comes
   from [posix_memalign] where the host has one, a smaller [align] from an
   allocation [align - MALLOC_ALIGN] bytes larger: on fudge (Core Ultra 5
   235, glibc) [posix_memalign] of 8 bytes on 128 took 33 ns, [malloc] 5.5. */
static void *heap_malloc(size_t n, size_t align, void **base) {
  size_t size = heap_size(n, align);
  if (align <= MALLOC_ALIGN) return *base = malloc(size);
#ifndef _WIN32
  if (align >= heap_page) {
    if (posix_memalign(base, align, size) != 0) return *base = NULL;
    return *base;
  }
#endif
  char *p = malloc(size);
  *base = p;
  if (p == NULL) return NULL;
  return p + (align - (uintptr_t)p % align) % align;
}

/* [v_n] bytes of the heap starting on a multiple of [heap_align], as a
   [char] bigarray, whose collection, or that of the last array over its
   bytes, returns their reservation of [heap_footprint]; a kept buffer of the
   size if there is one. Its pace takes the room the reservations leave in
   the host's budget of [v_budget] bytes. A failed
   allocation gives the kept buffers back and tries again once, then raises
   [Out_of_memory]. */
value caml_rig_heap_bytes(value v_n, value v_budget) {
  size_t n = (size_t)Long_val(v_n), align = heap_align(n);
  intnat budget = Long_val(v_budget), held = rig_heap_held();
  mlsize_t room = budget > held ? (mlsize_t)(budget - held) : 0;
  size_t size = heap_size(n, align);
  void *base = n >= heap_kept_from ? heap_take(size) : NULL;
  void *data;
  if (base != NULL)
    data = (char *)base + (align - (uintptr_t)base % align) % align;
  else {
    data = heap_malloc(n, align, &base);
    if (data == NULL) {
      heap_drop_all();
      data = heap_malloc(n, align, &base);
    }
    if (data == NULL) caml_raise_out_of_memory();
  }
  return heap_bigarray(base, data, n, room);
}

/* Bigarrays over memory */

/* Bigarrays over memory rig frees share a proxy whose first share
   is rig's own. The runtime frees a proxy, and the memory it names,
   only when its count falls to 0: rig's share keeps the runtime from
   ever freeing a device's or an io library's memory. The proxy names no
   memory, so the runtime's free of it would free nothing else. Rig
   gives up its share once the memory's buffers are collected and it is the
   last ([caml_rig_proxy_drop]), then frees the memory itself. */

value caml_rig_proxy_new(value unit) {
  (void)unit;
  struct caml_ba_proxy *p = malloc(sizeof *p);
  if (p == NULL) caml_raise_out_of_memory();
  atomic_store_explicit(&p->refcount, 1, memory_order_relaxed);
  p->data = NULL;
  p->size = 0;
  return Val_long((intnat)p);
}

/* The [v_n] bytes at [v_addr] as a [char] bigarray sharing the proxy
   [v_p]. No allocation runs between the array's and its proxy's setting,
   so the runtime never finalises it without the proxy. */
value caml_rig_proxy_bytes(value v_p, value v_addr, value v_n) {
  struct caml_ba_proxy *p = (struct caml_ba_proxy *)Long_val(v_p);
  intnat dim = Long_val(v_n);
  /* [CAML_BA_SUBARRAY]: the bytes are another owner's, so the array
     paces no collection as memory of the heap. */
  value ba = caml_ba_alloc(CAML_BA_CHAR | CAML_BA_C_LAYOUT | CAML_BA_MANAGED |
                               CAML_BA_SUBARRAY,
                           1, (void *)Long_val(v_addr), &dim);
  atomic_fetch_add_explicit(&p->refcount, 1, memory_order_relaxed);
  Caml_ba_array_val(ba)->proxy = p;
  return ba;
}

/* Gives up rig's share of the proxy [v_p] if it is the last, and
   frees the proxy: [true] then, as no bigarray over its memory is left.
   The count falls from 1 to 0 in one step, after the runtime's last
   decrement, which a view finalised on another domain made. */
value caml_rig_proxy_drop(value v_p) {
  struct caml_ba_proxy *p = (struct caml_ba_proxy *)Long_val(v_p);
  uintnat last = 1;
  if (!atomic_compare_exchange_strong_explicit(&p->refcount, &last, 0,
                                               memory_order_acq_rel,
                                               memory_order_acquire))
    return Val_false;
  free(p);
  return Val_true;
}

value caml_rig_bigarray_address(value ba) {
  return Val_long((intnat)Caml_ba_data_val(ba));
}

/* Bigarray.sub's primitive, which no header declares. */
CAMLextern value caml_ba_sub(value vb, value vofs, value vlen);

/* Gives the managed array [v] the proxy its sub-arrays share, if it has
   none, at most once whatever the domains that view [v] at once. Its first
   reference is [v]'s own, as the runtime counts it. A heap buffer's proxy
   names its allocation, which the last array over it keeps or frees
   ([heap_finalize]). */
static void ensure_proxy(value v) {
  struct caml_ba_array *b = Caml_ba_array_val(v);
  _Atomic(struct caml_ba_proxy *) *slot =
      (_Atomic(struct caml_ba_proxy *) *)&b->proxy;
  if ((b->flags & CAML_BA_MANAGED_MASK) == CAML_BA_EXTERNAL ||
      atomic_load_explicit(slot, memory_order_acquire) != NULL)
    return;
  struct caml_ba_proxy *proxy;
  if (Custom_ops_val(v) == &heap_ops) {
    struct heap_proxy *h = malloc(sizeof *h);
    if (h == NULL) caml_raise_out_of_memory();
    size_t n = (size_t)b->dim[0];
    proxy = &h->p;
    proxy->data = heap_base(b);
    /* the bytes [heap_finalize] keeps */
    proxy->size = heap_allocated(n);
    h->footprint = (intnat)heap_footprint(n);
    h->cycle = *heap_mark(b) >> HEAP_OFFSET_BITS;
  } else {
    proxy = malloc(sizeof *proxy);
    if (proxy == NULL) caml_raise_out_of_memory();
    proxy->data = b->data;
    proxy->size = b->flags & CAML_BA_MAPPED_FILE ? caml_ba_byte_size(b) : 0;
  }
  atomic_store_explicit(&proxy->refcount, 1, memory_order_relaxed);
  struct caml_ba_proxy *none = NULL;
  if (!atomic_compare_exchange_strong_explicit(
          slot, &none, proxy, memory_order_acq_rel, memory_order_acquire))
    free(proxy);
}

/* [v_len] elements of kind [v_kind] from byte [v_offset] of [v_src], over
   [v_src]'s storage, which lives as long as any array over it. */
value caml_rig_bigarray_view(value v_src, value v_kind,
                                     value v_offset, value v_len) {
  CAMLparam2(v_src, v_kind);
  CAMLlocal1(view);
  ensure_proxy(v_src);
  view = caml_ba_sub(v_src, Val_long(0),
                     Val_long(Caml_ba_array_val(v_src)->dim[0]));
  struct caml_ba_array *b = Caml_ba_array_val(view);
  b->data = (char *)b->data + Long_val(v_offset);
  b->flags = (b->flags & (CAML_BA_LAYOUT_MASK | CAML_BA_MANAGED_MASK |
                          CAML_BA_SUBARRAY)) |
             Int_val(v_kind);
  b->dim[0] = Long_val(v_len);
  CAMLreturn(view);
}

/* Copies [v_n] bytes between host addresses, releasing the runtime from
   64 KiB on. */
#define BLOCKING_BYTES (1 << 16)

value caml_rig_memmove(value v_dst, value v_src, value v_n) {
  void *dst = (void *)Long_val(v_dst);
  const void *src = (const void *)Long_val(v_src);
  size_t n = (size_t)Long_val(v_n);
  if (n == 0) return Val_unit;
  if (n >= BLOCKING_BYTES) {
    caml_enter_blocking_section_no_pending();
    memmove(dst, src, n);
    caml_leave_blocking_section();
  } else
    memmove(dst, src, n);
  return Val_unit;
}
