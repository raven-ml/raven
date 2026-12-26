(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Branches around work whose result is not used.

    A store writes only where its gate holds ({!Gater}), but what computes the
    stored value runs on every trip. A branch is a loop of one trip where the
    gate holds and none elsewhere: an {!Op.Range} bounded by [where gate 1 0].
    What the store alone reads runs in it, so that a trip whose gate fails skips
    that work and makes none of its accesses.

    The branches need no node of their own: whatever orders, lists and allocates
    loops handles them. C writes one as an [if], and instructions as a compare
    and a jump ({!Isa.ranges}). *)

val split : Ops.t -> Ops.t
(** [split sink] is the kernel [sink], its gates on its memory accesses and each
    {!Op.End} closing one range, with its gated stores in branches where one
    pays. It writes what [sink] writes, and reads no more.

    A gate, and the condition of a selection, is a conjunction of clauses.

    {b Selections.} A store to memory of a value that selects becomes two
    stores, one where some clauses of the selection all hold and one where they
    do not, each of the value there, if:
    - the clauses are those that are the same on every trip of the store's
      innermost loop;
    - the two sides of the loop's stores that select by them leave out, between
      them, at least 8 operations of that loop, loads included, not counting
      what a workgroup's threads run together, nor what a store to memory that
      the value loads after computes.

    What may trap keeps the guard that its own operands state, unless a branch
    that is made holds it: no side is chosen in the place or the gate of a load,
    nor in the operands of an integer quotient or remainder. Nor is one chosen
    in the operands of what a workgroup's threads run together
    ({!Uniform.is_collective}), as each thread reads those of the others.

    Each store then has its branch as any gated store does, taken once for all
    of the loop's trips. Of several such selections the one that leaves out most
    alone splits the store: each more would double the stores, and what they
    compute alike. A load that either store must wait for ({!Order.loads_first})
    runs before both.

    The stores of one loop that run as often share a branch where the clauses
    that all of them have hold, or else those under the same clauses share one,
    unless something that runs on every trip must stand between them. A store
    keeps its other clauses in the branch, as a gate or a branch of its own.
    Clauses that gate every effect of a loop and do not change in it are the
    loop's: the branch is around the loop, and is taken once for all of its
    trips.

    A range that threads run, each at a number of its own, is no loop: it starts
    before every branch. Where a store is in no loop, what is said here of the
    trips of its innermost loop is asked of the threads of its workgroup, along
    every axis they lie on, or of the workgroups where it names no thread:
    whether a clause or a gate is the same for each. The operations left out are
    then those that each thread runs. A store that runs once keeps its
    selections.

    {b What runs in a branch.} What computes for its stores alone, other loops
    included. What leaves something behind does not: a store of memory, a store
    of a register that a later trip or a node outside reads, and a loop that
    runs such a store. Nor does what a workgroup's threads run together: they
    may part at the branch. Each runs on every trip, with what it reads.

    {b When a branch pays.} A branch that the processor predicts costs what
    selecting the store's address does, and leaves its work out. One it predicts
    wrong costs some 64 operations more. So a branch, of one store or of
    several, is taken by:
    - all the clauses, if it leaves out a loop that is no branch, or at least
      that many operations;
    - else those that read from memory, in the innermost loop, only what the
      address of a store reads too. Such a clause is the same on each trip of
      that loop, or follows from its count, or tells whether the address is in
      bounds, as a scatter's does. It is taken to be predicted: a scatter of
      positions half of which are out of bounds at random loses by its branch.

    The other clauses stay as a gate in the branch. A branch by the second kind
    of clause is made where it spares more accesses of global memory than its
    jump costs. It spares the loads that it leaves out, and the stores that it
    leaves without a gate; those of any other memory, as a workgroup's shared
    memory, count for nothing. The jump costs one where its clauses may differ
    between a workgroup's threads ({!Uniform.varying}), as those that part there
    wait for each other after it, and none where they do not or where a
    workgroup is one thread ({!Uniform.one_thread}). So a store by itself keeps
    a gate at which threads may part. Where none may and a store keeps the
    greatest value, whether its place is in bounds is a branch around the load
    of what the place holds, and whether that is less is the store's gate.

    A store that no such clause gates keeps its gate, and so does a store to a
    register, which keeps what the register holds where the gate fails, and a
    load whose value is also read outside the branch. *)

val splits : Ops.t -> bool
(** [splits sink] is whether {!split} may change what [sink] runs: a store to
    memory is gated, or is made two by a selection. It reads [sink] alone,
    whether or not its effects are pinned ({!Simplify.pinned}). *)
