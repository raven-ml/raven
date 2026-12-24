(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Kernels of reductions, drawn, and what they compute.

    A kernel stores a value of 32-bit floats: sums of loads and of reductions,
    one inside another or beside it. Two reductions may close the same loop, and
    a load may leave some of the loops around it unread. The loops are a
    thread's, a workgroup's threads and lanes. *)

open Windtrap
open Tolk

type t
(** The type for kernels, each with the values that it loads. *)

val drawn : t Gen.t
(** [drawn] draws kernels. *)

val around_a_group : trips:int -> threads:int -> t Gen.t
(** [around_a_group ~trips ~threads] draws a loop of [trips] trips around a
    reduction over the [threads] threads of a workgroup. *)

val kernel : t -> Ops.t
(** [kernel d] is the graph of [d], its loops ranges and its axes chosen. *)

val stored : Renderer.t -> t -> (int * Dtype.const) list
(** [stored ren d] is what [d] stores, by its place, as {!Toy.run} runs it in
    the instructions of [ren], which are {!Toy.isa}'s. *)

val in_turn : t -> (int * Dtype.const) list
(** [in_turn d] is what [d] stores where the trips of each reduction combine in
    turn into the operation's identity, its loops nested by their axes, the
    first outermost, a trip's lanes with each other before, and then so do its
    threads' values. *)

(** {1:shapes Shapes} *)

val in_blocks : t -> bool
(** [in_blocks d] is whether a sum of [d] has more terms in a thread than
    {!Tolk.Chains.chain}, which adds them in blocks. *)

val in_order : t -> bool
(** [in_order d] is whether the kernel lowered from [d] stores what {!in_turn}
    does. It rounds otherwise where

    - a sum is added in blocks ({!in_blocks});
    - a sum's terms are products of lanes, whose last factor fuses with it;
    - a reduction closes a loop that its value does not read, whose trips are
      then one multiplication or power. *)

val adds_a_product : t -> bool
(** [adds_a_product d] is whether [d] sums products, of lanes or of trips. *)

val cover_shapes : t -> unit
(** [cover_shapes d] demands, by {!Windtrap.cover}, kernels where two reductions
    share a loop, close it one inside the other, or close two loops, each inside
    the other, a loop around a workgroup's reduction, reductions of lanes, a
    load that leaves a loop unread, and several outputs. *)
