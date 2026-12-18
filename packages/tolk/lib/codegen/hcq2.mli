(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

(** The calls of a schedule.

    This module reads what a call of a schedule ({!Schedule}) does: its buffers,
    the values it passes its program, what it writes, its name and its cost. *)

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

val call_values : Ops.t -> Ops.sint -> Ops.sint
(** [call_values call s] is [s], a launch size, a split's iterations or an
    estimate of [call]'s program, with each scalar parameter [v] it reads
    replaced by [call_value call v].

    Raises as {!call_value} does. *)

val get_call_kernel_args : Ops.t -> Ops.t -> Ops.t list
(** [get_call_kernel_args call prg] is what [call] passes for each parameter of
    the program [prg] ({!Shape.kernel_params}), in the order the program takes
    them: for a buffer, [call]'s argument in its slot; for a scalar, its
    {!call_value}, except the bounds of a split program's block
    ({!Ops.kernel_info.split}), which are [0] and the whole loop's iterations.

    Raises [Invalid_argument] if [prg] is not a linearized program. *)

val get_call_outs_ins : Ops.t -> int list * int list
(** [get_call_outs_ins call] is the positions among [call]'s arguments of the
    buffers it writes and of those it reads: a program's
    ({!Ops.program_info.outs} and {!Ops.program_info.ins}), [([0], [1])] for a
    copy, and [([], [])] for any other call. *)

val get_call_name : ?var_vals:(string * int) list -> Ops.t -> string
(** [get_call_name ~var_vals call] is how diagnostics name [call]: a program's
    kernel name, as its kernel gives it, or, for a copy, ["copy S, D <- E"] in
    yellow, where [S] is the size copied with the variables of [var_vals]
    (default [[]]) replaced by their values, and [D] and [E] the first seven
    characters of the devices of [call]'s destination and source arguments.

    Raises [Invalid_argument] for any other call. *)

val estimate_uop : Ops.t -> Ops.estimates
(** [estimate_uop call] is the cost of [call], seen through its {!Op.After}s: a
    program's kernel estimates as [call] runs it ({!call_values}), nothing where
    its kernel holds none, and, for a copy, its bytes as both memory touched and
    bytes loaded and stored. Any other call costs nothing. *)
