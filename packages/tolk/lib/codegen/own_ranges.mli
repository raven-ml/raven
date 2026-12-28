(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** A range of its own for each loop.

    Until a kernel's axes are chosen a range is an axis, and any of its
    reductions and stores may close it, whatever loops they run as. Lowered, a
    range is a loop. *)

val closes : Ops.t -> bool
(** [closes u] is [true] iff [u] is a reduction, an end, a stage or a back edge
    that closes a range. *)

val loops : Ops.t -> Ops.t list list
(** [loops sink] is the nodes of the kernel [sink] that close ranges, those that
    run as one loop together. Reductions and ends do where they close the same
    ranges, listed alike, within the same loops, unless one would wait for
    another, through loops that run together already. *)

val give : Ops.t -> Ops.t
(** [give sink] is the kernel [sink] with every range that is a loop closed by
    one of {!loops}. Of the loops over one range the first, listed sources
    first, keeps it, and each other runs over a copy ({!Ops.copy_range}). The
    ranges of threads are left alone.

    It is [sink] itself where no two loops share a range. *)

val clash : Ops.t -> string option
(** [clash sink] names two loops of [sink] that have one identity
    ({!Ops.axis_id}), if there are. *)

val unordered : Ops.t -> string option
(** [unordered sink] names two loops of [sink] over one range that runs in order
    ({!Ops.Axis_type.Loop}), ends or reductions, neither after the other, one of
    which loads, at any depth, a storage that the other, or what it comes after,
    stores, if there are. The load reads what was there before the kernel's
    stores, but where the two run as one loop its later trips would load what
    earlier ones stored. An index with no {!Ops.Op.Load} counts as loaded in
    each trip that its reader runs in, even one that is the same for all.

    Over a weak range no two trips meet at a cell that one of them writes. *)

val check : Ops.t -> string option
(** [check sink] is what is wrong with the loops of [sink], a kernel whose loops
    are lowered, if anything is: a {!clash}, or a range that not exactly one
    {!Op.End} or {!Op.Backedge} ends, unless its trips are workgroups or threads
    ({!Ops.Axis_type.Global}, {!Ops.Axis_type.Local}). *)
