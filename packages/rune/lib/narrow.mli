(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Widened values stored narrow where a construct passes them.

    A cast {e widens} where its result's dtype holds every value of its
    operand's dtype in more bits ({!Lower_arith.widens}). It commutes with an
    operation that only places its operand's elements and fills every other
    element with a value the narrower dtype holds exactly: each element is a
    widened one or the fill, so placing the narrower elements over the narrower
    fill, then widening, gives the same bits. Such an operation is a move, a
    copy, or an assembly whose visible pieces, those that hold an element from
    the last that covers the value in either direction along each axis on, are
    each such a placement of values of one narrower dtype, over a fill some
    element of that dtype widens to bit for bit, not a NaN, or hidden by a
    covering piece. A {e narrow chain} is a widening and such placements of it.

    A construct that compiles as a loop of its own, a scan, an iterate, a switch
    and a differentiated remat, is a call whose parameters and results cross its
    boundary in storage. Where a value crossing it, either way, ends a narrow
    chain and keeps no type, the chain is computed at the narrower dtype on the
    side that makes the value, and the side that reads it widens it with one
    cast:
    - a scan's rows and captures, a switch's captures and a differentiated
      remat's arguments are passed narrow, and the construct's program widens
      each where it reads it;
    - a differentiated remat's results and a scan's stacked outputs, which a
      call of their own stores before any reader runs, are computed narrow, and
      one cast after the construct widens each for its readers. So are the
      results of a remat that is not differentiated, which computes inline, and
      the cast fuses with their readers.

    A value keeps its type where a program returns it, directly or through
    copies and reshapes, at an output that leaves the program at its type, and
    at no output computed narrow. Those outputs are the results of the program
    {!program} narrows, a step's carry, a switch branch's results, a remat's
    sums, the results of every other construct's program, and a remat's result
    or a scan's stacked output that the program around the construct keeps. A
    value returned both ways is computed narrow, and the output at its type
    reads its cast. So chains compose through nested constructs: a remat's
    gradient that a scan's step returns is computed narrow, and the scan stacks
    it so. *)

val typed : Program.t -> bool array
(** [typed p] is, for each variable of [p], whether it keeps its type where each
    output of [p] leaves it at its type, as above: whether [p] returns it. A
    result's storage leaves the program at the result's type, and the lowering
    computes a copy or a reshape in its operand's storage, so storing such a
    value narrow would add a wide copy of it. Every other reader reads a widened
    value's narrow storage and widens it where it reads it: an operation, a
    construct that computes it inline, and a loop, which reads its narrow
    storage where it lies. *)

val program : Program.t -> Program.t
(** [program p] is [p] with each value its constructs, or those of a program it
    carries, pass narrow, as above. A chain's placements are computed at the
    narrower dtype, each once, and every other reader of a placed value, a
    construct or an output not narrowed included, reads the cast of its narrow
    value. The values of [p]'s outputs are those of [p]'s.

    It is [p] where nothing narrows. Otherwise the bases of the equations it
    rewrites are not in order, so it is a program to lower, never to prune
    ({!Program.prune}). *)
