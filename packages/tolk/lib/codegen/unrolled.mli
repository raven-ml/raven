(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** The unrolled lanes of a reduction.

    A reduce over lanes combines them in place, trip after trip, into a running
    value. {!reduce} fixes the order of the lanes and their roundings. A float
    sum adds its lanes in blocks of at most {!Chains.chain} terms. A sum of
    tensor cores' values feeds its running sum to each core as its accumulator.
    A sum of products adds each as one multiply-add ({!Mulacc}), on vectors
    where the renderer computes on them. *)

val reduce : ?into:Ops.t -> Renderer.t -> Ops.t -> Ops.t
(** [reduce ~into ren r] is the lanes that the reduce [r] reduces in place,
    combined in order on [ren], into the running value [into] if given. [r]'s
    ranges are ignored: the caller builds the loop over them.

    - A sum of cores' values is the last core's, each core's accumulator the sum
      up to it, where every lane is a core's, its accumulator zero.
    - A scalar of integers or booleans, where tolk fills [ren]'s vector
      registers ({!Renderer.fills_vectors}), combines its lanes by halves.
    - A sum that fuses ({!Mulacc.fuses}) on a renderer that computes on vectors
      adds each run of its output's last wide axis as one vector, which the
      running value holds so too. So does any reduce of at least 4 such lanes
      where tolk fills vector registers, unless its lanes leave out different
      elements, as a running sum's do. *)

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

val by_lanes : Renderer.t -> Ops.t -> Ops.t option
(** [by_lanes ren r] is [Some r'] where tolk fills [ren]'s vector registers and
    [r] combines integers or booleans, over ranges and lanes, to a scalar: [r']
    combines over its lanes alone what each has over the ranges, so that the
    loop's running value is a vector, and {!reduce} then combines its lanes by
    halves. It is [None] elsewhere. *)
