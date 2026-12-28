(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** The order in which a reduction combines its terms.

    {!nest} writes it in the kernel, as reduces one inside another: the blocks
    of a float sum, and the lanes that have running values of their own or
    combine by halves.

    A float sum adds its terms into running sums of at most {!chain} terms each,
    then adds those sums in order. Staging chooses how many terms a trip of a
    tensor core's loop ({!Stage.tile}) or of a staged product's
    ({!Stage.stages_product}) takes among the trips that leave those blocks as
    they are ({!val-block}), so that it never moves the order of a sum. *)

val chain : int
(** [chain] is the most terms a float sum adds into one running sum: [256]. *)

val held : int
(** [held] is the most bytes of a GPU thread's accumulators that are blocked
    into running sums of {!chain} terms: [320]. A sum whose accumulators take
    more keeps one running sum, since a nested sum holds two of each and its
    thread's registers would spill. *)

val innermost : Ops.t list -> Ops.t list
(** [innermost rs] is the serial ranges of a sum's ranges [rs], innermost first:
    those that run their trips in one thread, one after another (a weak range, a
    loop, an upcast's lanes), which nest by axis type, then by identity. *)

val block : lanes:int -> int -> int
(** [block ~lanes n] is the trips of a block of a sum's innermost range of [n]
    trips, each adding [lanes] terms: [n] where they all fit in {!chain} terms,
    and [1] where a trip's lanes leave room for fewer than two. Otherwise it is
    [n]'s greatest divisor that fits, where that is not [1] and fills at least
    half the room, or else the room, the last block short. *)

val nest : Renderer.t -> Ops.t -> Ops.t
(** [nest ren sink] is the kernel [sink], its axes expanded into lanes, with the
    order of each reduce written as reduces one inside another. Each of them
    combines its lanes in turn on every trip, a float sum's in blocks of
    {!chain} ({!Unrolled.reduce}), then the trips.

    - A float [Add] reduce that adds more than {!chain} terms a thread is an
      inner reduce of at most {!chain} terms from [+0], inside an outer one that
      adds the inner sums in order. A range that a block cuts is split. Where
      its blocks do not divide its trips, the last one runs the trips left, or,
      on a renderer with local threads, is padded with trips that read and write
      nothing and add [+0].
    - Lanes that are {!apart} are each reduced over the loop, and their values
      combined by halves outside it: the first half with the second while 4 or
      more are left and their number is even, and the rest in turn.
    - Lanes that combine by {!halves} do so in the same way inside the loop, on
      each trip.

    A reduce over a range whose trips no literal, nor a gate between a literal
    and none, states is not cut along it, and on a renderer with local threads
    one whose accumulators take more than {!held} bytes is not cut. *)

(** {1:lanes The order of lanes} *)

val apart : Renderer.t -> outputs:int -> lanes:int -> Ops.t list -> bool
(** [apart ren ~outputs ~lanes rs] is whether each of the [lanes] that a trip of
    a loop combines into each of the [outputs] values of the reduces [rs], which
    that loop runs together, has a running value of its own on [ren]: [ren]
    states its vector registers ({!Renderer.registers}), the outputs of each of
    [rs] leave part of one empty, the running values of all of [rs] take at most
    {!Renderer.accumulators} of them, and each of [rs] is a float sum, where the
    file states its [chains], or, where tolk fills the registers
    ({!Renderer.fills_vectors}), combines integers or booleans. {!nest} judges
    each reduce by itself. *)

val halves : Renderer.t -> Ops.t -> bool
(** [halves ren r] is whether the lanes of the reduce [r], where they are not
    {!apart}, combine by halves on [ren]: tolk fills its vector registers, and
    [r] combines integers or booleans to a scalar. No order of them changes a
    bit. *)

val computed_bytes : Dtype.t -> int
(** [computed_bytes dt] is the bytes a lane of [dt] takes in a host's registers
    while it is computed: those of [dt], and 4 for a narrower type. *)

(** {1:splitting Before the lanes expand}

    Staging nests some of a kernel's sums itself ({!Stage.panels}), before the
    kernel's axes expand, in the blocks that {!nest} gives them after. *)

val trips : Ops.t -> int option
(** [trips r] is the most trips the range [r] runs: its bound's, or the greater
    of the arms' where a gate selects between two bounds, and [None] where a
    bound is no literal. *)

val split : Renderer.t -> Ops.t -> Ops.t
(** [split ren sink] is the kernel [sink] with the ranges that {!nest} cuts
    split into blocks, and no sum nested. A kernel split once splits no further,
    so {!nest} gives [split ren sink] the sums it gives [sink]. *)

val nested : Renderer.t -> Ops.t -> (Ops.t * Ops.t list) option
(** [nested ren r] is [Some (block, over)] if [r] is a sum, in a kernel that
    {!split} gave, that {!nest} nests: [block] is the sum of one block, and
    [over] the ranges that its outer sum runs over. *)

val under : Ops.t -> Ops.t option
(** [under x] is the reduce that [x] is, through any reshapes and permutes. *)

val unblocked : Renderer.t -> Ops.t -> Ops.t list
(** [unblocked] is {!Codegen.unblocked}, on a result of {!nest}. *)
