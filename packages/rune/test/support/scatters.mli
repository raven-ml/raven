(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Scatters along the middle axis of three: 33 to 48 updates over 33 to 40
    positions, 1800 to 2400 updates over 1, 2 or 17 to 20 positions, and
    34,000 to 41,000 over 1000 to 6000, which threads take in chunks, and
    scatters into a donated target, updated in place, of 1 to 48 updates. *)

(** The type for how the positions reach the scatter: as drawn, or broadcast
    or transposed inside the traced function from fewer elements. *)
type positions =
  | Full  (** Drawn at the updates' shape [[p; k; q]]. *)
  | Trailing  (** Drawn at [[p; k; 1]], broadcast along the last axis. *)
  | Leading  (** Drawn at [[1; k; q]], broadcast along the first axis. *)
  | Transposed
      (** Drawn at [[1; k; p]], broadcast to [[q; k; p]], then transposed:
          broadcast along the last axis through a permutation. *)

type operands = {
  pos : int64 array;  (** At the shape {!type-positions} draws them at. *)
  into : Operand.t;
  updates : Operand.t;
}
(** The type for the values of a case. *)

type t = {
  dtype : Nx.Dtype.any;
  combine : Nx.combine;
  into_shape : int array;  (** [[p; n; q]]. *)
  updates_shape : int array;  (** [[p; k; q]]. *)
  positions : positions;
  donated : bool;  (** Whether the call donates [into]. *)
  operands : unit -> operands;
      (** The case's values. {!examples} build theirs at each call and hold
          none. *)
}
(** The type for cases. *)

val pp : Format.formatter -> t -> unit

val gen : t Windtrap.Gen.t
(** [gen] draws every dtype of {!examples}, each combine it takes, positions
    that repeat and fall outside the axis, each kind of {!positions}, and
    operands of {!Operand.draw}, a quarter of them many updates into few
    targets and an eighth many more into a thousand. An [Add] of floats draws
    halves of at most 8 in magnitude and zeros of both signs, which every
    order sums exactly: a narrow float's under many updates, zeros but for
    15 updates. *)

val examples : t list
(** [examples] holds a case of each combine of each kind of dtype, of each kind
    of {!positions}, with its target donated, of one or a few updates into a
    donated target, with its updates an offset view, of each narrow float's
    [Add] and each complex combine, of many updates into few targets, into 200,
    into 1050, in runs of several positions, and into 6000, more elements than a
    GPU's threads, and of [int32] and [int64] [Min] and [Max] of 98, 99 and 2000
    updates of one sign into one target. Of each float's and complex number's
    [Add], [Max] and [Min], and the [Max] and [Min] of [float8_e4m3fn], [int8],
    [uint8] and [bool], it holds 2000 updates into eight targets: some whose
    updates are all NaN or all the value the combine leaves unchanged, and [-0.]
    ones whose only update is a zero. *)

val plan : (module Nx.Devices) -> p:int -> n:int -> q:int -> k:int -> int * int
(** [plan s ~p ~n ~q ~k] is the runs of positions and the chunks of updates that
    a scatter of [[p; k; q]] updates into [[p; n; q]] takes on [s]'s first
    device ({!Rune.Lower.scatter_plan}). *)

val law : ?flushes:bool -> (module Nx.Devices) -> t -> unit
(** [law ~flushes s c] checks that a compiled call on [s]'s first device gives
    eager's values on the host, with no call evaluated: integers and booleans
    exactly, floats with every NaN read as one ({!Witness.codes}). With
    [~flushes:true] (default [false]), for a device that flushes float32's
    subnormals to zero, a case where an operand or eager's result holds a
    nonzero float or part below float32's least normal reads each zero and each
    such value as one. It covers each combine, each kind of dtype and of
    {!positions}, positions broadcast along the trailing axes and positions not,
    a donated target, one of a few updates, a position outside the axis, a
    narrow float's [Add], an offset view of the updates, each complex combine,
    many updates into few targets, an integer extreme of updates of one sign
    into one target, and one in chunks: on a GPU, of a thread to each position
    and of a thread to several. *)

val laws : ?flushes:bool -> (module Nx.Devices) -> t list -> unit
(** [laws ~flushes s cs] is [law ~flushes s] of each case, the cases' calls
    compiled as one program, but for one eager refuses, which compiles alone
    ({!Batch.checks}). *)
