(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

(** The calls of a schedule.

    A schedule is an {!Op.Linear} of calls ({!Schedule}). This module reads what
    a call does: its buffers, the values it passes its program, what it writes,
    its name and its cost. *)

val get_call_arg_uops : Ops.t -> Ops.t list
(** [get_call_arg_uops call] is the buffer arguments of [call]: its arguments
    without its scalar ones, the variables it binds and the values it passes. *)

val get_call_kernel_args : Ops.t -> Ops.t -> Ops.t list
(** [get_call_kernel_args call prg] is what [call] passes for each parameter of
    the program [prg] ({!Shape.kernel_params}), in the order the program takes
    them: for a buffer, [call]'s argument in its slot; for a scalar parameter
    that a slot names, [call]'s argument in that slot, an expression of the
    loops around [call]; for a named variable, the variable [call] binds to its
    name, whose value holds where a run does not bind the name, or else the
    variable, at slot [-1], that a run binds by name. The bounds of a split
    program's block ({!Ops.kernel_info.split}) are those of its whole loop.

    Raises [Invalid_argument] if [prg] is not a linearized program. *)

val call_value : Ops.t -> Ops.t -> Ops.t
(** [call_value call v] is what [call] passes its program's scalar parameter
    [v]: for a nameless parameter, [call]'s argument in its slot; for a
    variable, the variable [call] binds to its name, whose value holds where a
    run does not bind the name, or else the variable, at slot [-1], that a run
    binds by name. Any other node is itself.

    Raises [Failure] if a nameless parameter's slot lies past [call]'s
    arguments, and [Invalid_argument] if it is negative. *)

val call_values : Ops.t -> Ops.t -> Ops.t
(** [call_values call u] is [u], a launch size, a split's iterations or an
    estimate of [call]'s program, with each scalar parameter replaced by what
    [call] gives it: a nameless parameter, [call]'s argument in its slot; a
    variable, the variable [call] binds to its name, or else the variable, at
    slot [-1], that a run binds by name.

    Raises [Failure] if a nameless parameter's slot lies past [call]'s
    arguments, and [Invalid_argument] if it is negative. *)

val get_call_outs_ins : Ops.t -> int list * int list
(** [get_call_outs_ins call] is the positions among [call]'s arguments of the
    buffers it writes and of those it reads: a program's
    ({!Ops.program_info.outs} and {!Ops.program_info.ins}), [([0], [1])] for a
    copy, and [([], [])] for any other call. *)

val get_call_name :
  ?var_vals:(string * int) list -> Ops.t -> Ops.t list -> string
(** [get_call_name ~var_vals call bufs] is how diagnostics name [call], whose
    buffers are [bufs]: a program's kernel name, as its kernel gives it, or, for
    a copy, ["copy S, D <- E"] in yellow, where [S] is the size copied with the
    variables of [var_vals] (default [[]]) replaced by their values, and [D] and
    [E] the first seven characters of the destination's and the source's
    devices.

    Raises [Invalid_argument] for any other call. *)

val estimate_uop : Ops.t -> Ops.estimates
(** [estimate_uop call] is the cost of [call], seen through its {!Op.After}s: a
    program's kernel estimates, nothing where its kernel holds none, and, for a
    copy, its bytes as both memory touched and bytes loaded and stored. Any
    other call costs nothing. *)
