/*---------------------------------------------------------------------------
   Copyright (c) 2026 The Raven authors. All rights reserved.
   SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*/

/* Reading buffers, and the host's caches, from C.

   A library that computes on host memory in C, such as nx's CPU kernels,
   reads a buffer (an OCaml value of type Rig.Buffer.t) through these
   functions. Each may be called with the domain lock held only, and each
   but rig_buffer_wait reads the value without allocating. The address a
   buffer gives stays valid while the value is reachable. A function that
   releases the domain lock registers each buffer it reads as a root before,
   and claims and releases only while holding the lock: the claim lives in
   the OCaml heap, which a compaction moves. */

#ifndef RIG_H
#define RIG_H

#include <stddef.h>
#include <caml/mlvalues.h>

/* On Windows each library's stubs are a DLL, which flexdll links when a
   bytecode program or a toplevel loads it. A direct call reaches 2 GiB, and
   another DLL may lie farther. Outside rig these functions are dllimport, so
   each call goes through a pointer, which reaches any address. rig's dune
   defines RIG_EXTERN as extern for its own C. */
#ifndef RIG_EXTERN
#ifdef _WIN32
#define RIG_EXTERN __declspec(dllimport) extern
#else
#define RIG_EXTERN extern
#endif
#endif

/* The host address of [b]'s first byte, or NULL if the host does not
   address [b]'s memory, as for Mapped memory, whose window the host writes
   only inside rig's OCaml calls. */
RIG_EXTERN void *rig_buffer_host(value b);

/* The number of [b]'s bytes. */
RIG_EXTERN size_t rig_buffer_bytes(value b);

/* 1 if [b] lies over memory that something other than [b]'s device holds,
   a bigarray or another device's memory, such as a host borrow of a file's
   pages, and 0 otherwise: Rig.Buffer.is_borrowed. A read of such memory
   may wait on the system for any time, as a read of a file's page that is
   not in memory does. It reads [b] alone and allocates nothing. */
RIG_EXTERN int rig_buffer_borrowed(value b);

/* The stable identity span of [b]: its first byte is at [*first] in the space
   [*space]. Space 0 is this process's host memory, at host addresses.
   Any other space is one memory's, at offsets within it, and no other
   memory shares it while [b] is reachable. Views and borrows keep their
   allocation's space and their offset in it, including when io pages are first
   mapped. Equal spaces with intersecting ranges share bytes. Distinct spaces
   may alias: an io memory and a bigarray over its mapped pages are one such
   pair. rig_buffers_overlap includes these aliases. A buffer of no bytes
   shares none. */
RIG_EXTERN void rig_buffer_span(value b, intnat *space, intnat *first);

/* Answers 1 if the [a_bytes] bytes of [a] from its byte [a_first] and the
   [b_bytes] bytes of [b] from its byte [b_first] share a byte of memory, and
   0 otherwise. It compares bytes where Rig.Buffer.overlaps compares whole
   words: of the views Rig.Buffer.view a ~first:a_first ~length:a_bytes and
   b's, it is 1 only where Rig.Buffer.overlaps is true. Each
   range must lie within its buffer, with no bound negative or past
   rig_buffer_bytes. A range that does not aborts the process, as
   rig_buffer_release does for a claim the caller does not hold. A dead
   buffer's range is that range of the place Rig.Buffer.overlaps gives the
   buffer, though no view of it can be made. Beyond the buffers' spans, it
   reads the host address of the pages a borrow mapped for an io memory, and
   maps no pages itself. It makes no view, takes no lock and never releases
   the domain lock, so a [@@noalloc] external may call it, also inside a lock
   (Rig's domains section). */
RIG_EXTERN int rig_buffers_overlap(value a, intnat a_first, intnat a_bytes,
                                   value b, intnat b_first, intnat b_bytes);

/* The reason [b] is dead, as Rig.Buffer.dead gives it, as a C string in
   the OCaml heap; NULL if [b] is live. Like String_val's, the pointer holds
   only until the caller next allocates, runs OCaml code or releases the
   domain lock, any of which may move the string. A caller that keeps the
   reason copies its bytes first, into memory of its own or into an OCaml
   string it allocated, reading the reason again after that allocation. */
RIG_EXTERN const char *rig_buffer_why(value b);

/* Claims

   Host code that reads or writes a buffer's bytes claims its memory
   first, as Rig.Buffer.read does, so that no take on another domain
   (Rig.Buffer.take) writes it while the code runs. It then reads or writes
   if the claim answers RIG_CLAIMED, and after rig_buffer_wait if it answers
   RIG_WAIT; on RIG_LOST, whose wait raises, it touches nothing. A claim
   that meets a take or a free under way on another domain spins until that
   step ends: one C call that runs no OCaml code, about as long as a claim
   of each buffer it takes. */

enum rig_access { RIG_READ, RIG_READ_WRITE };

enum rig_claim {
  RIG_CLAIMED,  /* claimed, and the work the access must follow is done */
  RIG_WAIT,     /* claimed: call rig_buffer_wait before the access */
  RIG_LOST,     /* claimed: rig_buffer_wait answers Rig.Lost at once,
                   waiting for no work */
  RIG_DEAD,     /* not claimed: rig_buffer_why gives the reason */
  RIG_READ_ONLY /* not claimed: RIG_READ_WRITE of a buffer that admits
                   only reads (Rig.Buffer.access) */
};

/* Claims [b]'s memory for [access], and holds no claim on RIG_DEAD and
   RIG_READ_ONLY. It is
   RIG_CLAIMED if the work submitted before the claim that the access must
   follow is done, as Rig.Buffer.wait states it; work
   submitted after it is the caller's to exclude. It is RIG_WAIT, holding
   the claim, if every point the access must follow that is not reached as
   the host last read its device's word is a live device's. It is RIG_LOST,
   holding the claim, if [b]'s memory is a lost device's, or any point the
   access must follow is a lost device's and not done, whatever else is
   pending, as Rig.Lost states it. A loss is never undone: a caller that
   will not wait may end its claims at once. A buffer just made answers
   RIG_CLAIMED, since memory reused from a device's cache carries no earlier
   use. */
RIG_EXTERN enum rig_claim rig_buffer_claim(value b, enum rig_access access);

/* Waits for the work that an access of [b] for [access] must follow, as
   Rig.Buffer.wait does, for a caller that holds a claim rig_buffer_claim
   answered RIG_WAIT or RIG_LOST. After RIG_LOST it waits for nothing and
   answers Rig.Lost. Either way, a call made inside a lock answers
   Invalid_argument (Rig's domains section). The wait runs OCaml code: driver
   calls, signal handlers, the collector, other threads. So it is never
   called from a [@@noalloc] external, and every value its caller uses
   after it, [b] included, is a registered root. It answers unit, or the
   exception the wait raised, Rig.Lost, Sys.Break or that Invalid_argument
   among others; the claim stays held either way. */
RIG_EXTERN caml_result rig_buffer_wait(value b, enum rig_access access);

/* Ends a claim that rig_buffer_claim made through [b], or through a buffer
   that shares its claims: one that views, through Rig.Buffer.view, the
   buffer [b] views or is. Buffers over the same memory from another take or
   borrow do not share them. Ending a claim the caller does not hold ends
   another reader's. */
RIG_EXTERN void rig_buffer_release(value b);

/* Claims the memory of buffers[0..n) for access[k], every claim or none,
   as rig_buffer_claim claims each in turn. It is -1 if it claimed every
   buffer, with answer[k] RIG_CLAIMED, RIG_WAIT or RIG_LOST for each;
   otherwise it is the index of the first buffer refused, answer[that] says
   why (RIG_DEAD, RIG_READ_ONLY), and nothing is held. It
   allocates nothing and never releases the runtime, so [buffers] may point
   into an OCaml block. A buffer may appear more than once: claims count. */
RIG_EXTERN int rig_buffers_claim(int n, const value *buffers,
                                 const enum rig_access *access,
                                 enum rig_claim *answer);

/* Ends the claims rig_buffers_claim made on buffers[0..n), as
   rig_buffer_release ends each. */
RIG_EXTERN void rig_buffers_release(int n, const value *buffers);

/* The host's caches

   A library that tunes host code to the caches of the host's processor
   reads their bytes here, as the system states them. */

enum rig_cache {
  RIG_CACHE_L1D, /* the largest level-1 data cache of a core, the
                    performance cores' where cores differ */
  RIG_CACHE_L2,  /* a core's share of its level-2 cache, its bytes over
                    the cores that share it, a core's hardware threads
                    counted once, the largest where cores differ */
  RIG_CACHE_LAST /* the largest cache: Rig.cache_bytes of Rig.host */
};

/* The bytes of the host's cache [c], 0 where the system does not state
   them. The system is read at the first call for [c], and every later call
   answers the same. It takes no lock and never releases the domain lock,
   and may be called from any thread. */
RIG_EXTERN size_t rig_host_cache_bytes(enum rig_cache c);

/* For rig's tests

   rig_counted () is the number of counted calls of any device that the
   calling thread is inside: from the count's start, before the driver's
   call or the host's stores into a window that its flush follows, to its
   end, the turn of a device that may block included ([Dev.counted] and
   [Dev.stores] in rig's sources). OCaml reads it through the external
   caml_rig_counted, of type unit -> int. */
RIG_EXTERN int rig_counted(void);

/* rig_mapped_bytes () is the bytes of host memory rig holds mapped on Linux,
   apart from the C library's heap, whose own counts leave them out: buffers,
   those kept for reuse included, and a software device's memory. It is 0 on
   another system. */
RIG_EXTERN size_t rig_mapped_bytes(void);

/* caml_rig_software_new, of type nativeint -> nativeint, is a new software
   device's C state over the word at its argument, as Rig.software makes it:
   a struct whose first field points to the device's struct rig_driver
   (rig_edge.h). caml_rig_software_drop, of type nativeint -> unit, frees
   such a state, which no call of its driver may then use. */
RIG_EXTERN value caml_rig_software_new(value word);
RIG_EXTERN value caml_rig_software_drop(value state);

#endif
