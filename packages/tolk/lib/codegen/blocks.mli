(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** A host program's loop in blocks.

    A launch of a host program runs one of its loops in blocks, in parallel on
    the host's cores ({!Ops.type-split}): each block runs the iterations from
    one parameter, its first, up to another. *)

val fill : int
(** [fill] is the blocks that fill a host: [32]. *)

val can_split : Ops.t list -> Ops.t -> bool
(** [can_split nodes r] is [true] iff the kernel of [nodes] can run its loop [r]
    in blocks:
    - it is an output loop no optimisation claimed ({!Ops.Axis_type.Weak}),
      whose bound the launch computes ({!Ops.known_at_launch}) and may be two or
      more;
    - a grid can end where it does, whatever its variables hold: it runs from
      [1] to {!most_iterations} iterations. A block runs no iteration past the
      loop's end, so the launch's grid is the loop; none is empty, and a prime
      count is a grid of that many blocks. So a loop whose count may be 0 runs
      whole, on one core;
    - every store to memory, call and code runs in it ({!Postrange.misses}),
      since each block runs every effect of the kernel, and there is one;
    - no back edge repeats it ({!Postrange.in_backedges}). *)

val most_iterations : int
(** [most_iterations] is [2{^32} - 1], the most groups or threads along an axis
    of a launch's grid, and so the most iterations of a loop that runs in
    blocks. *)

val split : Ops.t -> Ops.t
(** [split sink] is the lowered kernel [sink] whose loop that can ({!can_split})
    runs the iterations of one block, recorded in {!Ops.kernel_info.split}: of
    the loops that can, the one of most trips up to 32, the blocks that fill a
    host; of those, the one that gives the most blocks whose stores share no
    cache line of 128 bytes, its trips times the fraction of a line by which
    every store to memory moves at a trip, a store whose step is no constant
    moving a whole line; of those, the one of most trips, the first in
    {!Ops.toposort}'s order. It is [sink] if no loop can. *)

val bounds : names:string list -> int -> Dtype.t -> Dtype.value -> Ops.t * Ops.t
(** [bounds ~names slot dt n] is the parameters of a block's first iteration, in
    [slot], and of the one after its last, in [slot + 1], of type [dt] and from
    [0] to [n]. A launch knows them by their slots: their names, none of
    [names], only name them in the source. *)

val estimates : Ops.kernel_info -> Ops.t list -> Ops.estimates
(** [estimates k lines] is the cost of the instructions [lines] of the kernel
    [k] ({!Renderer.Estimates.of_uops}), without its index arithmetic, all its
    blocks counted: its loop's parameters span the whole loop. *)

val work : ops:int -> bytes:int -> int
(** [work ~ops ~bytes] is the work of [ops] operations and [bytes] bytes moved,
    in operations: the greater of the two, 4 bytes weighing as one operation. *)

val block_work : int
(** [block_work] is the least {!val-work} worth a block of its own. *)
