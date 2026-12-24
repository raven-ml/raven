(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** The unrolled lanes of a reduction.

    A reduce over lanes combines them in place, trip after trip, into a running
    value, or each into a running value of its own ({!by_lanes}). {!reduce}
    fixes the order of the lanes and their roundings. A float sum adds its lanes
    in blocks of at most {!Chains.chain} terms. A sum of tensor cores' values
    feeds its running sum to each core as its accumulator. A sum of products
    adds each as one multiply-add ({!Mulacc}), on vectors where the renderer
    computes on them. *)

val reduce : ?into:Ops.t -> Renderer.t -> Ops.t -> Ops.t
(** [reduce ~into ren r] is the lanes that the reduce [r] reduces in place,
    combined in order on [ren], into the running value [into] if given. [r]'s
    ranges are ignored: the caller builds the loop over them.

    - A sum of cores' values is the last core's, each core's accumulator the sum
      up to it, where every lane is a core's, its accumulator zero.
    - A scalar of integers or booleans, where tolk fills [ren]'s vector
      registers ({!Renderer.fills_vectors}), combines its lanes by halves.
    - A sum that fuses ({!Mulacc.factors}) on a renderer that computes on
      vectors adds each run of its output's last wide axis as one vector, which
      the running value holds so too. So does any reduce of at least 4 such
      lanes where tolk fills vector registers, unless its lanes leave out
      different elements, as a running sum's do. *)

val accumulated : slot:int -> Ops.t -> (Ops.t -> Ops.t -> Ops.t) -> Ops.t
(** [accumulated ~slot r combined] is the value of the reduce [r] read from an
    accumulator, a register buffer numbered [slot], after the effect
    [combined acc init]: the loops that combine [r]'s trips into the accumulator
    [acc] once [init] has set it to the operation's identity, which it does in
    each trip of the loops around [r]. *)

val widest : Renderer.t -> Ops.t -> Ops.t option
(** [widest ren r] is [Some r'] where {!reduce} combines [r] in runs and the
    widest axis of its output, the last of them on a tie, is followed by another
    of several lanes: [r'] has that axis last and permutes the result back, so
    that a conversion that differs along it is computed on whole vectors
    ({!Heuristic_host.conversion_lanes}). It is [None] elsewhere. *)

val halves : Renderer.t -> Ops.t -> bool
(** [halves ren r] is whether {!reduce} combines the lanes of the reduce [r] by
    halves on [ren]: tolk fills its vector registers, and [r] combines integers
    or booleans to a scalar by an operation that vectors have. The order of its
    lanes then changes no bit. *)

val computed_bytes : Dtype.t -> int
(** [computed_bytes dt] is the bytes a lane of [dt] takes in a host's registers
    while it is computed: those of [dt], and 4 for a narrower type. *)

val apart : Renderer.t -> outputs:int -> lanes:int -> Ops.t list -> bool
(** [apart ren ~outputs ~lanes rs] is whether each of the [lanes] that a trip of
    a loop combines into each of the [outputs] values of the reduces [rs], which
    that loop runs together, has a running value of its own on [ren]: [ren]
    states its vector registers ({!Renderer.registers}), the outputs of each of
    [rs] leave part of one empty, the running values of all of [rs] take at most
    {!Renderer.accumulators} of them, and each of [rs] is a float sum, where the
    file states its [chains], or, where tolk fills the registers
    ({!Renderer.fills_vectors}), combines integers or booleans by an operation
    that vectors have. *)

val by_lanes : Renderer.t -> Ops.t -> Ops.t option
(** [by_lanes ren r] is [Some x], [x] the value of the reduce [r] with a running
    value for each of its unrolled lanes. Each lane is reduced over [r]'s ranges
    by itself, so that the loop's running values fill vectors, and the lanes'
    values are then combined by halves, their first half with their second,
    while 4 or more are left and their number is even, and the rest in order.

    It is [Some] where [r] unrolls lanes in a loop and they are {!apart}, [r]
    judged by itself. *)
