(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** The order of a kernel's loads and stores.

    The nodes of a kernel run in an order that only their dependencies fix. A
    load and a store that reach one element give a different value in each
    order, so one must depend on the other: the store on the value the load
    reads, or the later of the two on the earlier through an {!Op.After} of its
    storage, of its index or of the bound of a loop it runs in.
    {!Linearizer.linearize} happens to list a loop's loads before its stores,
    but an instruction ({!Isa}) is neither, and stands wherever its dependencies
    leave it.

    Accesses of two parameters are taken to be of two storages. *)

val check : Ops.t -> unit
(** [check sink] raises [Invalid_argument], naming the kernel [sink] and the two
    accesses, if the kernel holds a load and a store of one storage that may
    reach one element, neither of which depends on the other. That
    {!Linearizer.add_control_flow} runs a loop after a sibling makes nothing in
    the one depend on the other: which of two it runs first is its choice.

    Two accesses may reach one element unless the bounds of the difference of
    their starts, or the steps it takes in a loop, show their runs apart in each
    trip of the loops both run in: element 4 is apart from each [8 * i]. Two
    trips of such a loop run in turn, whatever they reach. The gates of the
    accesses play no part, and accesses of elements of two sizes always may. So
    [check] refuses every kernel with such a pair, and may refuse one whose
    accesses are apart for a reason it does not see.

    Only [sink]'s own loads and stores count, not what a call or its body does
    to a buffer it is passed. Nor is a race between threads a pair: two threads
    that reach one element, each in its trip of one hardware index.

    [sink] is a lowered kernel ({!Codegen.full_rewrite_to_sink}): its loops are
    chained, and each load and store goes through an {!Op.Index} or an
    {!Op.Shrink}, not cast, of a parameter or a buffer. *)
