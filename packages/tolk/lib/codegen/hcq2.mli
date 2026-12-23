(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

(** The calls of a schedule.

    This module reads what a call of a schedule ({!Schedule}) does: its buffers,
    the values it passes its program and its cost. *)

val get_call_arg_uops : Ops.t -> Ops.t list
(** [get_call_arg_uops call] is the buffer arguments of [call]: its arguments
    without its scalar ones, the variables it binds and the values it passes. *)

val call_value : Ops.t -> Ops.t -> Ops.t
(** [call_value call v] is what [call] passes its program's scalar parameter
    [v]: for a nameless parameter, [call]'s argument in its slot; for a
    variable, the variable [call] binds to its name, whose value is a default
    that a run's binding of the name overrides, or else the variable, at slot
    [-1], that a run binds by name. Any other node is itself.

    Raises [Failure] if a nameless parameter's slot lies past [call]'s
    arguments, and [Invalid_argument] if it is negative. *)

val call_scalars : Ops.t -> Ops.sint -> (Ops.t * Ops.t) list
(** [call_scalars call s] is each scalar parameter [v] that [s] reads, with
    [call_value call v]. [s] is a launch size, a split's iterations or an
    estimate of [call]'s program.

    Raises as {!call_value} does. *)

val call_values : Ops.t -> Ops.sint -> Ops.sint
(** [call_values call s] is [s] with each scalar parameter it reads replaced by
    what [call] passes it ({!call_scalars}).

    Raises as {!call_value} does. *)

val get_call_kernel_args : Ops.t -> Ops.t -> Ops.t list
(** [get_call_kernel_args call prg] is what [call] passes for each parameter of
    the program [prg] ({!Shape.kernel_params}), in the order the program takes
    them: for a buffer, [call]'s argument in its slot; for a scalar, its
    {!call_value}, except the bounds of a split program's block
    ({!Ops.kernel_info.split}), which are [0] and the whole loop's iterations.

    Raises [Invalid_argument] if [prg] is not a linearized program. *)

val estimate_uop : Ops.t -> Ops.estimates
(** [estimate_uop call] is the cost of [call], seen through its {!Op.After}s: a
    program's kernel estimates as [call] runs it ({!call_values}), nothing where
    its kernel holds none, and, for a copy, its bytes as both memory touched and
    bytes loaded and stored. Any other call costs nothing. *)
