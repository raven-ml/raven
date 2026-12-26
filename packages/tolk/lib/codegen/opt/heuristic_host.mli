(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

(** The host's rules of the hand-coded optimisations.

    On the host a kernel's lanes are counted in its target's vector registers:
    the accumulators of its reduces take at most half of them, and each
    conversion and each iteration a bounded number of lanes. These rules decide
    what a GPU, whose outputs are its threads, does not count. {!Heuristic}
    states what a kernel gets from them. *)

val on_host : Postrange.Scheduler.t -> bool
(** [on_host k] is [true] iff [k] renders for the [CPU] device. *)

val budgeted : Postrange.Scheduler.t -> bool
(** [budgeted k] is [true] iff [k] renders for the [CPU] device of a renderer
    that knows its vector registers. *)

val unroll_whole : int
(** [unroll_whole] is 32, the longest reduce axis the unroll takes whole. *)

val together : Ops.t -> Ops.t -> bool
(** [together a b] is [true] iff the reduces [a] and [b] hold their accumulators
    at once: [a] is [b], they close a common range, one runs inside a range the
    other closes, or one's value is a source of the other's body. *)

val contraction_unroll : Postrange.Scheduler.t -> int option
(** [contraction_unroll k] is, on a host that knows its registers, the last
    unrollable axis of [k]'s contraction ({!Heuristic_common.contraction}) where
    [k]'s last unrollable axis is a sum's that is not {!together} with the
    contraction and sums fewer terms; [None] otherwise. The unroll then takes
    it. *)

type thread
(** The count of a kernel's values against its renderer's thread registers
    ({!Renderer.t.thread_registers}): the values in the order the linearizer
    lists them, made once for the splits one decision weighs. *)

val thread : Postrange.Scheduler.t -> thread option
(** [thread k] is the count of [k]'s values as they stand, [None], which
    linearizes nothing, where [k]'s renderer states no thread registers. *)

(** How {!within_thread} weighs a kernel's values. *)
type count =
  | All  (** Each value in its lanes. *)
  | Serial
      (** In a kernel that reduces, a value other than a load that no reduce
          reads, directly or through other values, in one lane, each reduce's
          results held in their lanes until the last such value that reads them;
          the others in their lanes. *)
  | Stores
      (** What the kernel stores alone, as [Serial] weighs it: its reduces'
          results and the values no reduce reads; the others weigh nothing. *)

val within_thread :
  ?count:count ->
  thread option ->
  (int * int) list ->
  Postrange.Scheduler.t ->
  bool
(** [within_thread ~count t splits k] is whether [k]'s {!live_registers},
    counted by [t] and weighed as [count] says ([All] by default), stay within
    its renderer's thread registers once each [(axis, n)] of [splits] splits [n]
    lanes off [axis] ([0] for the axis whole), a value weighed in its lanes that
    runs inside the axis weighing [n] times as many. [t] is {!val-thread}[ k].
    It is [true] where [t] is [None]. *)

val fits :
  thread option ->
  ?count:count ->
  ?upcast:int * int ->
  ?unroll:int * int ->
  Postrange.Scheduler.t ->
  bool
(** [fits t ~count ~upcast ~unroll k] is whether [k] stays within the host's
    budget and within its thread's registers ({!within_thread}, weighed as
    [count] says) once [upcast] splits [n] lanes off an axis, given as
    [(axis, n)], and [unroll] unrolls an axis by [n] lanes, [0] for whole. The
    host's budget holds off the host. *)

val words : Dtype.t -> int
(** [words dt] is the 32-bit registers a value of [dt] takes in a lane: a
    boolean one, as a comparison's result held for a selection does, and a weak
    type, whose width is not committed, one. *)

val peak : int -> last:(int -> int) -> (int -> int) -> int
(** [peak n ~last weight] is the most that [n] values listed in an order hold at
    once, where value [i] holds [weight i] from its place to place [last i], at
    least [i] and below [n]. *)

val live_registers : Ops.t -> int
(** [live_registers sink] is {!Heuristic.live_registers}. *)

val host_elementwise : Postrange.Scheduler.t -> bool
(** [host_elementwise k] is [true] iff [k] renders for the host and holds no
    reduce. *)

val upcast_vectors : Postrange.Scheduler.t -> unit
(** [upcast_vectors k] upcasts the last output axes of [k], a kernel without a
    reduce, while its lanes have room: those of 64 bytes or, where [k]'s
    renderer selects instructions, of four registers for a kernel of chains and
    copies, and of one for a kernel of many independent operations. There, an
    axis of at most 16 that they hold goes whole, unless
    {!Store_lanes.takes_within} holds of it, and another that they do not divide
    is cut. An axis that a power of two divides takes its lanes even from such a
    loop: what the rows compute outside it would have none, and over many rows
    they run several long chains at once, where the loop has the lanes of one
    register. *)

val upcast_contiguous : packed:bool -> Postrange.Scheduler.t -> unit
(** [upcast_contiguous ~packed k] upcasts the axis [k]'s stores write at unit
    stride. Where a whole upcast of it, of at most 16, fits the budget with a
    whole unroll and their lanes then decide a gate that reads both, it takes
    the axis whole. Otherwise, when every access reading the axis does so at
    unit stride, it takes the largest power of two that fills a vector and fits.
    In a kernel that sums products an access may instead read the axis apart and
    the last reduce axis at unit stride, its lanes gathered by a transpose: the
    axis then takes the largest power of two that fills one register and fits,
    and the output axis the gathering accesses do not read the largest that fits
    beside it. An access may also read the axis apart in blocks of at least 16
    consecutive terms of its sum: the run of the last reduce axis it reads times
    the terms of the reduce axes after it whose loops run around it. In a kernel
    that sums products, an axis whose largest power-of-two divisor holds fewer
    than 16 bytes of lanes is first padded to a multiple of 16 bytes, where that
    adds at most a third of its extent.

    If [packed], the operands that read the axis are to be read from panels
    ({!Stage.panels}): the axis takes the lanes of a vector, whether they read
    it apart or not, and the output axis they do not read the largest power of
    two that fits beside it. *)

val unroll_vector :
  Postrange.Scheduler.t -> fits:(int -> bool) -> int -> int -> unit
(** [unroll_vector k ~fits unrolled axis] unrolls [axis] by the largest power of
    two that fills a vector beside the [unrolled] lanes and that [fits] admits.
*)

val unrolled_lanes : Postrange.Scheduler.t -> Ops.t -> int list
(** [unrolled_lanes k r] is the lanes an unroll of the long range [r] of [k]'s
    reduces may take, the most first: 4, and those of two registers or fewer
    where the reduces over [r] have a running value for each of them
    ({!Unrolled.apart}), or where none has and each combines integers or
    booleans in instructions that tolk selects ({!Unrolled.halves}), within the
    trip. It is 4 alone where the target's registers are not known. *)

val cut_long_reduce : Postrange.Scheduler.t -> unit
(** [cut_long_reduce k] cuts the last reduce axis of [k]
    ({!Postrange.Scheduler.cut_reduce}) where it is longer than {!unroll_whole},
    none of {!unrolled_lanes} divides it and [k]'s one reduce combines its lanes
    by halves: its length would else keep the whole axis from taking lanes. *)

val unroll_room : Postrange.Scheduler.t -> bool
(** [unroll_room k] is whether the lanes [k] has upcast leave an unroll room:
    fewer registers of them than the target has, where the target knows its
    registers. *)

val share_decodes : Postrange.Scheduler.t -> Ops.t -> unit
(** [share_decodes k m] upcasts the output axes along which the decoded operands
    of [k]'s summed product [m] read one value, so a tile's rows share a decode
    of it. *)

val tile_rows : Renderer.t -> int option
(** [tile_rows ren] is {!Heuristic.tile_rows}. *)

val tile_outputs : Renderer.t -> Dtype.t -> int option
(** [tile_outputs ren dt] is {!Heuristic.tile_outputs}. *)

val copy_entries : Dtype.t -> int
(** [copy_entries dt] is {!Heuristic.copy_entries}. *)

val held_registers : Postrange.Scheduler.t -> Renderer.registers -> int
(** [held_registers k file] is {!Heuristic.held_registers}. *)
