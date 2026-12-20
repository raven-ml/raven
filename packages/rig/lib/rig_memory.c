/*---------------------------------------------------------------------------
   Copyright (c) 2026 The Raven authors. All rights reserved.
   SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*/

/* The readers of buffers rig.h declares. Nothing here blocks but
   rig_buffer_wait, which runs Rig.Buffer.wait. A claim, a take, a free or
   an unborrow that meets another step under way spins until it ends. */

#include <string.h>

#define CAML_NAME_SPACE
#include <caml/alloc.h>
#include <caml/bigarray.h>
#include <caml/callback.h>
#include <caml/fail.h>
#include <caml/memory.h>
#include <caml/mlvalues.h>

#include "rig.h"
#include "rig_stubs.h"

/* Copies the [v_n] bytes of the string [v_s] from [v_i] into the host
   buffer [v_b] from [v_j]. With the runtime held: the string is in the
   OCaml heap, and the buffer, which holds its memory, is reachable. */
value caml_rig_blit_string(value v_s, value v_i, value v_b, value v_j,
                           value v_n) {
  size_t n = (size_t)Long_val(v_n);
  if (n > 0)
    memcpy((char *)rig_buffer_host(v_b) + Long_val(v_j),
           String_val(v_s) + Long_val(v_i), n);
  return Val_unit;
}

/* Copies [v_n] bytes of the host buffer [v_src] from [v_i] into the bytes
   [v_b] from [v_j]. With the runtime held, as above. */
value caml_rig_blit_bytes(value v_src, value v_i, value v_b, value v_j,
                          value v_n) {
  size_t n = (size_t)Long_val(v_n);
  if (n > 0)
    memcpy(Bytes_val(v_b) + Long_val(v_j),
           (char *)rig_buffer_host(v_src) + Long_val(v_i), n);
  return Val_unit;
}

/* Sets the [v_n] bytes of the host buffer [v_b] from [v_j] to the byte
   [v_c]. With the runtime held, as above. */
value caml_rig_set_bytes(value v_b, value v_j, value v_n, value v_c) {
  size_t n = (size_t)Long_val(v_n);
  if (n > 0)
    memset((char *)rig_buffer_host(v_b) + Long_val(v_j), Int_val(v_c), n);
  return Val_unit;
}

/* Reading buffers

   A buffer is the record { mem; offset; length; claim }, its claim
   { word; why }, its memory { dev; host; address; handle; alloc; lease },
   its lease, the immediate [Unleased] or a borrow's block
   [Lease { claim; on; ... }], its allocation { owner; host; entry; token; keep;
   ... }, the allocation's entry { owner; backing; bytes; access; stamps;
   ... } and a device { index; opened; name; machine; ... }, as rig's Def
   module lays them out. */

enum { DEVICE_INDEX, DEVICE_OPENED, DEVICE_NAME, DEVICE_MACHINE };
enum { BUFFER_MEM, BUFFER_OFFSET, BUFFER_LENGTH, BUFFER_CLAIM };
enum { CLAIM_WORD, CLAIM_WHY };
enum { MEMORY_DEV, MEMORY_HOST, MEMORY_ADDRESS, MEMORY_HANDLE, MEMORY_ALLOC,
       MEMORY_LEASE };
enum { LEASE_CLAIM, LEASE_ON };
enum { ALLOC_OWNER, ALLOC_HOST, ALLOC_ENTRY, ALLOC_TOKEN, ALLOC_KEEP };

/* The tag of an allocation's keep [Bigarray _], the caller's bigarray, its
   second constructor with an argument, after [Heap _]. */
#define KEEP_BIGARRAY 1

/* A device's machine when it is this process's: [Here], the machine type's
   first constant constructor. */
#define MACHINE_HERE Val_int(0)
enum { ENTRY_OWNER, ENTRY_BACKING, ENTRY_BYTES, ENTRY_ACCESS, ENTRY_STAMPS,
       ENTRY_MAPS, ENTRY_UNMAPS, ENTRY_PAGES };

/* A claim's word as rig's Memory module lays it out: from 0 up, a bit for
   memory outside the claims, the step per claim from bit 1 and the step per
   unborrow under way from bit 40; CLAIM_STEP while a take, a free or an
   unborrow holds it, which only an empty word becomes; CLAIM_ENDED once one
   ended the claim, for good. */
#define CLAIM_ONE 2
#define CLAIM_UNBORROW ((intnat)1 << 40)
#define CLAIM_STEP (-1)
#define CLAIM_ENDED (-2)

/* A spin's pause while another domain's step holds a word at CLAIM_STEP:
   the core's hint that it spins, as rig's pool spins. */
static inline void relax(void) {
#if defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#elif defined(__aarch64__)
  __asm__ __volatile__("yield");
#endif
}

/* A field another domain writes. Read after the claim's compare-and-set,
   which acquires, so it shows what the release of any earlier claim
   published. */
static value load_field(value v, int i) {
  return atomic_load_explicit((_Atomic value *)&Field(v, i),
                              memory_order_relaxed);
}

/* The allocation [b] lies in. */
static value alloc_of(value b) {
  return Field(Field(b, BUFFER_MEM), MEMORY_ALLOC);
}

/* The lease of [b]'s memory record: a block for a borrow's, the immediate
   [Unleased] for every other record's. */
static value lease_of(value b) {
  return Field(Field(b, BUFFER_MEM), MEMORY_LEASE);
}

static _Atomic value *word_of(value c) {
  return (_Atomic value *)&Field(c, CLAIM_WORD);
}

/* [b]'s claims: its own, and its lease's, Val_unit where it has none. */
static value claim_of(value b) { return Field(b, BUFFER_CLAIM); }

static value lease_claim(value b) {
  value l = lease_of(b);
  return Is_block(l) ? Field(l, LEASE_CLAIM) : Val_unit;
}

static int ended(value c) {
  return atomic_load_explicit(word_of(c), memory_order_acquire) ==
         Val_long(CLAIM_ENDED);
}

/* Adds [step] to [c]'s word once no step holds it at CLAIM_STEP, spinning
   while one does: whether it did, which it does not once [c] ended. The
   compare-and-set acquires. The loop is in C, so nothing polls between its
   read and its add. */
static int add_live(value c, intnat step) {
  _Atomic value *word = word_of(c);
  value w = atomic_load_explicit(word, memory_order_relaxed);
  for (;;) {
    if (Long_val(w) >= 0) {
      if (atomic_compare_exchange_weak_explicit(
              word, &w, Val_long(Long_val(w) + step), memory_order_acquire,
              memory_order_relaxed))
        return 1;
    } else if (w == Val_long(CLAIM_ENDED))
      return 0;
    else {
      relax();
      w = atomic_load_explicit(word, memory_order_relaxed);
    }
  }
}

/* Ends a claim on [c]: one subtraction of the tagged step. If [c] held no
   claim, the word the subtraction left matches none of the claims' states,
   so the process aborts. */
static void word_end(value c, const char *who) {
  value w = atomic_fetch_sub_explicit(
      word_of(c), Val_long(CLAIM_ONE) - Val_long(0), memory_order_release);
  if (Long_val(w) % CLAIM_UNBORROW < CLAIM_ONE)
    caml_fatal_error("%s: no read claim to end", who);
}

/* A claim on each of [b]'s claims: whether [b] is live, holding none
   otherwise. */
static int claim_add(value b) {
  if (!add_live(claim_of(b), CLAIM_ONE)) return 0;
  value l = lease_claim(b);
  if (l != Val_unit && !add_live(l, CLAIM_ONE)) {
    word_end(claim_of(b), "claim_add");
    return 0;
  }
  return 1;
}

/* Ends a claim through [b]: its lease's, then its own. */
static void claim_end(value b, const char *who) {
  value l = lease_claim(b);
  if (l != Val_unit) word_end(l, who);
  word_end(claim_of(b), who);
}

void *rig_buffer_host(value b) {
  value mem = Field(b, BUFFER_MEM);
  intnat host = Long_val(Field(mem, MEMORY_HOST));
  if (host < 0) return NULL;
  return (char *)host + Long_val(Field(b, BUFFER_OFFSET));
}

/* An io memory's published pages add a local host alias to its stable span.
   Looking for that alias never asks its device to map any pages. */
static intnat cached_host(value b) {
  value entry = load_field(alloc_of(b), ALLOC_ENTRY);
  /* [pages] publishes its bigarray with caml_modify's release store. There
     is no claim or device lock here to acquire that publication for us. */
  value pages = atomic_load_explicit((_Atomic value *)&Field(entry, ENTRY_PAGES),
                                     memory_order_acquire);
  if (Is_block(pages))
    return (intnat)Caml_ba_data_val(Field(pages, 0)) +
           Long_val(Field(b, BUFFER_OFFSET));
  return 0;
}

size_t rig_buffer_bytes(value b) {
  return (size_t)Long_val(Field(b, BUFFER_LENGTH));
}

int rig_buffer_borrowed(value b) {
  value mem = Field(b, BUFFER_MEM);
  value alloc = Field(mem, MEMORY_ALLOC);
  value keep = load_field(alloc, ALLOC_KEEP);
  return Field(mem, MEMORY_DEV) != Field(alloc, ALLOC_OWNER) ||
         (Is_block(keep) && Tag_val(keep) == KEEP_BIGARRAY);
}

/* Memory of this process's host lies at its host address. Other memory is
   named by its entry's stamps, which no other memory shares: a device's
   addresses or handles would not do, as memories of a handle-named device
   lie at handles a few bytes apart. An io memory retains these coordinates
   when its pages become host-addressable through cached_host. */
void rig_buffer_span(value b, intnat *space, intnat *first) {
  value alloc = alloc_of(b);
  intnat host = Long_val(Field(alloc, ALLOC_HOST));
  intnat offset = Long_val(Field(b, BUFFER_OFFSET));
  value machine = Field(Field(alloc, ALLOC_OWNER), DEVICE_MACHINE);
  if (host >= 0 && machine == MACHINE_HERE) {
    *space = 0;
    *first = host + offset;
    return;
  }
  *space = Long_val(load_field(load_field(alloc, ALLOC_ENTRY), ENTRY_STAMPS));
  *first = offset;
}

/* [b]'s bytes and where they lie, as struct rig_side holds them. */
static void side_span(value b, struct rig_side *s) {
  intnat space, first;
  rig_buffer_span(b, &space, &first);
  s->space = space;
  s->first = first;
  s->alias = space == 0 ? 0 : cached_host(b);
  s->bytes = rig_buffer_bytes(b);
}

/* Whether [a] and [b] share a byte, or with [words] a word: each range
   rounded out to whole words of its space, by address or by offset. */
static int sides_meet(const struct rig_side *a, const struct rig_side *b,
                      int words) {
  if (a->bytes == 0 || b->bytes == 0) return 0;
  intptr_t x = a->first, y = b->first;
  if (a->space != b->space) {
    if (a->space != 0) x = a->alias;
    if (b->space != 0) y = b->alias;
    if (x == 0 || y == 0) return 0;
  }
  intptr_t x_end = x + (intptr_t)a->bytes, y_end = y + (intptr_t)b->bytes;
  if (words) {
    intptr_t w = RIG_WORD_BYTES;
    x &= -w;
    y &= -w;
    x_end = (x_end + w - 1) & -w;
    y_end = (y_end + w - 1) & -w;
  }
  return x < y_end && y < x_end;
}

int rig_sides_overlap(const struct rig_side *a, const struct rig_side *b) {
  return sides_meet(a, b, 0);
}

void rig_buffer_side(value b, int local, struct rig_side *s) {
  value mem = Field(b, BUFFER_MEM);
  side_span(b, s);
  s->handle = local ? (uint64_t)Long_val(Field(mem, MEMORY_HOST))
                    : (uint64_t)Nativeint_val(Field(mem, MEMORY_HANDLE));
  s->offset = (uint64_t)Long_val(Field(b, BUFFER_OFFSET));
  s->local = local;
}

/* [b]'s side narrowed to its [bytes] bytes from its byte [first]. A range
   outside [b] is the caller's bug, which aborts as a release of no claim
   does. */
static void side_range(value b, intnat first, intnat bytes,
                       struct rig_side *s) {
  intnat n = (intnat)rig_buffer_bytes(b);
  if (first < 0 || bytes < 0 || first > n || bytes > n - first)
    caml_fatal_error("rig_buffers_overlap: %" ARCH_INTNAT_PRINTF_FORMAT
                     "d bytes from byte %" ARCH_INTNAT_PRINTF_FORMAT
                     "d lie outside the buffer's %" ARCH_INTNAT_PRINTF_FORMAT
                     "d",
                     bytes, first, n);
  side_span(b, s);
  s->first += first;
  if (s->alias != 0) s->alias += first;
  s->bytes = (size_t)bytes;
}

int rig_buffers_overlap(value a, intnat a_first, intnat a_bytes, value b,
                        intnat b_first, intnat b_bytes) {
  struct rig_side x, y;
  side_range(a, a_first, a_bytes, &x);
  side_range(b, b_first, b_bytes, &y);
  return rig_sides_overlap(&x, &y);
}

/* Whether the two whole buffers share a word, as Rig.Buffer.overlaps
   answers, or with [v_bytes] a byte; their ranges need no check. */
value caml_rig_buffer_meet(value b, value other, value v_bytes) {
  struct rig_side x, y;
  side_span(b, &x);
  side_span(other, &y);
  return Val_bool(sides_meet(&x, &y, !Bool_val(v_bytes)));
}

intnat caml_rig_cached_host(value b) { return cached_host(b); }

value caml_rig_cached_host_byte(value b) {
  return Val_long(caml_rig_cached_host(b));
}

/* rig_buffer_span for Buffer.space and Buffer.first. */
intnat caml_rig_span_space(value b) {
  intnat space, first;
  rig_buffer_span(b, &space, &first);
  return space;
}

intnat caml_rig_span_first(value b) {
  intnat space, first;
  rig_buffer_span(b, &space, &first);
  return first;
}

value caml_rig_span_space_byte(value b) {
  return Val_long(caml_rig_span_space(b));
}

value caml_rig_span_first_byte(value b) {
  return Val_long(caml_rig_span_first(b));
}

/* As Memory.why: the lease's reason if its unborrow ended it under [b]'s
   claim, else the claim's. */
const char *rig_buffer_why(value b) {
  value l = lease_of(b), c = claim_of(b);
  if (Is_block(l) && ended(Field(l, LEASE_CLAIM)) &&
      Field(l, LEASE_ON) == c)
    return String_val(Field(Field(l, LEASE_CLAIM), CLAIM_WHY));
  if (ended(c)) return String_val(Field(c, CLAIM_WHY));
  return NULL;
}

/* Claims */

/* Whether the device [d] is lost. Its slot's line answers while it names
   the device ([struct rig_line]): a device whose slot passed on has
   ended. */
static int dev_lost(value d) {
  struct rig_line *l = &rig_lines[Int_val(Field(d, DEVICE_INDEX))];
  int s = atomic_load_explicit(&l->state, memory_order_acquire);
  return s != RIG_LIVE ||
         atomic_load_explicit(&l->owner, memory_order_acquire) !=
             Long_val(Field(d, DEVICE_OPENED));
}

/* What [a], the answer for the points before [p], becomes with [p]: a
   point a lost device did not reach answers RIG_LOST whatever else does,
   so a wait gets past none; one not done answers RIG_WAIT. */
static enum rig_claim follow(enum rig_claim a, uint64_t p) {
  if (a == RIG_LOST || rig_point_done(p)) return a;
  return rig_point_lost(p) ? RIG_LOST : RIG_WAIT;
}

/* The answer for the work of the stamps [s] an access must follow: that of
   each device's last write, or of every use if [every], and of the point
   folded into the head, read after the words. Out of line, so that a claim
   of memory with no stamps saves no registers for it. */
static __attribute__((noinline)) enum rig_claim follow_stamps(struct rig_stamps *s, int every) {
  struct rig_stamps *head = s;
  enum rig_claim a = RIG_CLAIMED;
  for (int end = 0; s != NULL && a != RIG_LOST && !end;
       s = atomic_load_explicit(&s->next, memory_order_acquire))
    for (int i = 0; i < RIG_USES && !end; i++) {
      int64_t p = rig_stamps_followed(s, i, every);
      if (p < 0) end = 1;
      else if (p != 0) a = follow(a, (uint64_t)p);
    }
  uint64_t folded = rig_stamps_folded(head);
  return folded != 0 ? follow(a, folded) : a;
}

/* The first point of the stamps [v_st] a lost device did not reach: of
   their uses if [v_every], of their writes otherwise, then the point folded
   into their head; 0 for none. A wait that would block reads it first, so
   it waits out no work ahead of a loss. */
value caml_rig_stamps_lost(value v_st, value v_every) {
  int every = Bool_val(v_every);
  struct rig_stamps *head = (struct rig_stamps *)Long_val(v_st);
  int end = 0;
  for (struct rig_stamps *s = head; s != NULL && !end;
       s = atomic_load_explicit(&s->next, memory_order_acquire))
    for (int i = 0; i < RIG_USES && !end; i++) {
      int64_t p = rig_stamps_followed(s, i, every);
      if (p < 0) end = 1;
      else if (p != 0 && rig_point_lost((uint64_t)p))
        return Val_long((intnat)p);
    }
  uint64_t p = rig_stamps_folded(head);
  return Val_long(p != 0 && rig_point_lost(p) ? (intnat)p : 0);
}

/* The point folded into the head of the stamps [v_st] that every access
   follows; 0 for none. */
value caml_rig_stamps_folded(value v_st) {
  return Val_long(
      (intnat)rig_stamps_folded((struct rig_stamps *)Long_val(v_st)));
}

/* The work an access of the live [b] must follow, its every use if
   [every], else each device's last write: RIG_LOST if [b]'s device or its
   memory's owner is lost, else as follow_stamps answers. The caller holds
   a claim of [b] or its words, so no free returns the stamps meanwhile. */
static inline __attribute__((always_inline)) enum rig_claim
followed(value b, int every) {
  value dev = Field(Field(b, BUFFER_MEM), MEMORY_DEV);
  value alloc = alloc_of(b);
  value owner = Field(alloc, ALLOC_OWNER);
  if (dev_lost(dev) || (owner != dev && dev_lost(owner))) return RIG_LOST;
  value entry = load_field(alloc, ALLOC_ENTRY);
  struct rig_stamps *s =
      (struct rig_stamps *)Long_val(load_field(entry, ENTRY_STAMPS));
  return s == NULL ? RIG_CLAIMED : follow_stamps(s, every);
}

/* A claim refuses an ended claim, so a claimed buffer is live. Work that is
   not done keeps the claim: the caller waits under it, so no take writes
   the memory between the wait and the access, and a loss's wait raises
   it. Inlined into each claim of a list's buffers. */
static inline __attribute__((always_inline)) enum rig_claim
claim_checked(value b, enum rig_access access, int every) {
  if (access == RIG_READ_WRITE &&
      Field(load_field(alloc_of(b), ALLOC_ENTRY), ENTRY_ACCESS) == Val_int(0))
    return RIG_READ_ONLY;
  if (!claim_add(b)) return RIG_DEAD;
  return followed(b, every);
}

enum rig_claim rig_buffer_claim(value b, enum rig_access access) {
  return claim_checked(b, access, access == RIG_READ_WRITE);
}

/* Rig.Buffer.wait, which buffer.ml registers, found once. */
static _Atomic(const value *) buffer_wait;

caml_result rig_buffer_wait(value b, enum rig_access access) {
  const value *f = atomic_load_explicit(&buffer_wait, memory_order_acquire);
  if (f == NULL) {
    f = caml_named_value("rig.buffer.wait");
    if (f == NULL)
      caml_fatal_error("rig_buffer_wait: Rig.Buffer.wait is not registered");
    atomic_store_explicit(&buffer_wait, f, memory_order_release);
  }
  return caml_callback2_res(*f, b, Val_int(access));
}

/* A read claim through [v_b] for Memory.claim, once its own
   compare-and-set failed: whether [v_b] is live. */
value caml_rig_claim_add(value v_b) { return Val_bool(claim_add(v_b)); }

/* The claim of [v_b]'s lease for Memory.claim, which holds a claim of [v_b]'s
   own and whose compare-and-set on the lease's failed: whether [v_b] is
   live, holding neither claim otherwise. */
value caml_rig_lease_claim_add(value v_b) {
  if (add_live(lease_claim(v_b), CLAIM_ONE)) return Val_true;
  word_end(claim_of(v_b), "caml_rig_lease_claim_add");
  return Val_false;
}

/* Ends a read claim of Memory.claim. */
value caml_rig_claim_drop(value v_b) {
  claim_end(v_b, "caml_rig_claim_drop");
  return Val_unit;
}

void rig_buffer_release(value b) { claim_end(b, "rig_buffer_release"); }

void rig_buffers_release(int n, const value *buffers) {
  for (int k = 0; k < n; k++) claim_end(buffers[k], "rig_buffers_release");
}

int rig_buffers_claim(int n, const value *buffers,
                      const enum rig_access *access,
                      enum rig_claim *answer) {
  for (int k = 0; k < n; k++) {
    enum rig_claim a = rig_buffer_claim(buffers[k], access[k]);
    answer[k] = a;
    if (a == RIG_DEAD || a == RIG_READ_ONLY) {
      rig_buffers_release(k, buffers);
      return k;
    }
  }
  return -1;
}

/* Steps

   A take or a free is one step. It holds the word of each claim it ends at
   CLAIM_STEP, which only an empty word becomes: no claim or bit. Under them
   it checks each buffer, then ends each claim, its reason first, or gives
   every word back, changing nothing. A claim or mark that meets CLAIM_STEP
   spins until the word comes back, and one that meets CLAIM_ENDED is
   refused. A step never waits while it holds a word, so whatever a spinner
   holds, the step it waits for ends.

   An unborrow counts on its buffer's claim, which a step waits out as it
   waits out a held word, so no step ends the claim meanwhile, and holds its
   lease's word to end it. It records the claim it ended the lease
   under, so the reason of each buffer is that of the call that killed it:
   the unborrow's for the buffers on that claim, and a take's or a free's
   for those on an earlier one, dead before. */

/* Holds the empty [word] at CLAIM_STEP: whether it was empty. Otherwise
   [*seen] is the word it found. */
static int hold_empty(_Atomic value *word, value *seen) {
  *seen = Val_long(0);
  return atomic_compare_exchange_strong_explicit(
      word, seen, Val_long(CLAIM_STEP), memory_order_acquire,
      memory_order_acquire);
}

/* Ends the held claim [c] with the reason [why], stored first, so that a
   buffer found dead shows it. */
static void end_claim(value c, value why) {
  caml_modify(&Field(c, CLAIM_WHY), why);
  atomic_store_explicit(word_of(c), Val_long(CLAIM_ENDED),
                        memory_order_release);
}

/* Whether a step that could not hold the word [w] waits it out: another
   step holds it, or it counts unborrows alone. */
static int waits(value w) {
  return w == Val_long(CLAIM_STEP) ||
         (Long_val(w) > 0 && Long_val(w) % CLAIM_UNBORROW == 0);
}

/* Spins while a step would wait [word] out. */
static void await_given(_Atomic value *word) {
  while (waits(atomic_load_explicit(word, memory_order_relaxed))) relax();
}

/* What the step of a take or a free answers when it ended every claim, and
   when a word held a claim or bit; otherwise, the index of a buffer it
   found dead or lost. STEP_BUSY is a try's answer alone: another step held
   a word. */
#define STEP_ALL (-1)
#define STEP_USED (-2)
#define STEP_BUSY (-3)

/* Whether [c] is the claim of one of the first [n] buffers of the list
   [bs]. */
static int among(value bs, intnat n, value c) {
  for (; n > 0; bs = Field(bs, 1), n--)
    if (claim_of(Field(bs, 0)) == c) return 1;
  return 0;
}

/* Gives back the words of the first [n] buffers of [bs]. */
static void give_all(value bs, intnat n) {
  for (; n > 0; bs = Field(bs, 1), n--)
    atomic_store_explicit(word_of(claim_of(Field(bs, 0))), Val_long(0),
                          memory_order_release);
}

/* One try of the step: holds the word of each buffer of [bs] in turn, and
   stops at the first that is not empty or whose buffer is dead. The
   buffer's lease cannot end under the hold, since an unborrow claims the
   word first. [*busy] is the word another step held, for STEP_BUSY. */
static intnat step_try(value bs, value why, int lost, _Atomic value **busy) {
  intnat held = 0, answer = STEP_ALL, found = STEP_ALL;
  value l;
  for (l = bs; l != Val_emptylist; l = Field(l, 1), held++) {
    value b = Field(l, 0), c = claim_of(b), lc = lease_claim(b), seen;
    if (!hold_empty(word_of(c), &seen)) {
      if (seen == Val_long(CLAIM_ENDED))
        answer = held;
      else if (!waits(seen) || among(bs, held, c))
        answer = STEP_USED;
      else {
        *busy = word_of(c);
        answer = STEP_BUSY;
      }
      break;
    }
    if (lc != Val_unit && ended(lc)) {
      answer = held++;
      break;
    }
    if (lost && found == STEP_ALL && followed(b, 1) == RIG_LOST) found = held;
  }
  if (answer == STEP_ALL) answer = found;
  if (answer != STEP_ALL) {
    give_all(bs, held);
    return answer;
  }
  for (l = bs; l != Val_emptylist; l = Field(l, 1))
    end_claim(claim_of(Field(l, 0)), why);
  return STEP_ALL;
}

/* The step of Buffer.take and Buffer.free over the buffers of the list
   [v_bs]: holds each one's word if it is empty, and checks it live and,
   with [v_lost], its work no lost device's. If every word was empty and
   every buffer live and, with [v_lost], no work lost, it ends each
   buffer's claim with the reason [v_why], so that every buffer made before
   is dead; otherwise it gives back the words it held, changing nothing. A
   word that is not empty answers before a buffer found lost. A memory
   twice in [v_bs] finds its second word held by the step itself:
   STEP_USED. A word another step holds is waited for with no word held,
   then the step tries again, so its answer is the one it would give after
   that step. It allocates nothing, and a claim that meets one of its words
   spins while one try holds them: for [n] buffers, [n] compare-and-sets,
   and checks and walks of stamps. */
value caml_rig_buffers_end(value v_bs, value v_why, value v_lost) {
  _Atomic value *busy = NULL;
  intnat answer;
  while ((answer = step_try(v_bs, v_why, Bool_val(v_lost), &busy)) ==
         STEP_BUSY)
    await_given(busy);
  return Val_long(answer);
}

/* Buffer.unborrow's step: ends [v_b]'s lease's claim with the reason [v_why]
   where no claim through the borrow keeps it, so that the borrow's buffers
   are dead and a claim through it that follows is refused. Its count on
   [v_b]'s own claim keeps a take or free of the memory waiting until the
   end, and fails if one ended the claim first. Another unborrow holding the
   lease's word counts so too, and waits for nothing. It is 1 if it ended
   the claim, 0 if a claim kept it, and 2 if [v_b] is dead. */
value caml_rig_lease_end(value v_b, value v_why) {
  value c = claim_of(v_b), l = lease_of(v_b), lc = Field(l, LEASE_CLAIM);
  _Atomic value *word = word_of(lc);
  value seen;
  intnat answer = 1;
  if (!add_live(c, CLAIM_UNBORROW)) return Val_long(2);
  while (!hold_empty(word, &seen)) {
    if (seen != Val_long(CLAIM_STEP)) {
      answer = seen == Val_long(CLAIM_ENDED) ? 2 : 0;
      break;
    }
    await_given(word);
  }
  if (answer == 1) {
    caml_modify(&Field(l, LEASE_ON), c);
    end_claim(lc, v_why);
  }
  atomic_fetch_sub_explicit(word_of(c),
                            Val_long(CLAIM_UNBORROW) - Val_long(0),
                            memory_order_release);
  return Val_long(answer);
}

/* Keeps

   A keep (Rig.Buffer.keep) claims each claim of its record, its buffers' and
   their leases', in one step that runs no OCaml code, then marks the record
   held, so a take either finds a claim and refuses, or ends a claim first
   and the keep, refused, holds none. */

/* The record's mark: held, or being ended by a release; 0 before and after,
   or where it held nothing. */
#define HOLDS_HELD 1
#define HOLDS_ENDING 2
enum { HOLDS_CLAIMS, HOLDS_MARK };

static _Atomic value *held_of(value h) {
  return (_Atomic value *)&Field(h, HOLDS_MARK);
}

/* Claims each claim of the record [v_h] and marks it held: whether it
   did, holding none where one ended. */
value caml_rig_claims_hold(value v_h) {
  value cs = Field(v_h, HOLDS_CLAIMS);
  mlsize_t n = Wosize_val(cs);
  for (mlsize_t i = 0; i < n; i++)
    if (!add_live(Field(cs, i), CLAIM_ONE)) {
      while (i > 0) word_end(Field(cs, --i), "Rig.Buffer.keep");
      return Val_false;
    }
  atomic_store_explicit(held_of(v_h), Val_long(HOLDS_HELD),
                        memory_order_release);
  return Val_true;
}

/* Ends the claims of the record [v_h] if it holds them. A release moves the
   mark from HOLDS_HELD to HOLDS_ENDING, ends the claims, then clears the
   mark, so of two releases on two domains one ends them. The other,
   finding HOLDS_ENDING, spins until the mark clears: the first is inside
   this call, which runs no OCaml code. Each returns once the claims have
   ended. */
value caml_rig_claims_unhold(value v_h) {
  _Atomic value *mark = held_of(v_h);
  value seen = Val_long(HOLDS_HELD);
  if (!atomic_compare_exchange_strong_explicit(mark, &seen,
                                               Val_long(HOLDS_ENDING),
                                               memory_order_acquire,
                                               memory_order_acquire)) {
    while (atomic_load_explicit(mark, memory_order_acquire) ==
           Val_long(HOLDS_ENDING))
      relax();
    return Val_unit;
  }
  value cs = Field(v_h, HOLDS_CLAIMS);
  for (mlsize_t i = 0; i < Wosize_val(cs); i++)
    word_end(Field(cs, i), "Rig.Buffer.release");
  atomic_store_explicit(mark, Val_long(0), memory_order_release);
  return Val_unit;
}
