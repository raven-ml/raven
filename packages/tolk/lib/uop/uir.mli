(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

(** Graphs as text, one node a line.

    Diagnostics print a graph as UIR:

    {v
    %0 = param 4 slot=0 dtype=f32
    %1 = range 4 slot=0
    %2 = index %0 %1
    %3 = store %2 1.0
    %4 = end %3 %1
    %5 = sink %4 name=test
    v}

    A line is [%i = op srcs args], separated by spaces: the node's position
    among the lines, from [0]; its operation in lower case, coloured
    ({!Helpers.colored}) if [color] (default [true]); its sources; then its
    argument as [key=value] pairs. A source with a line is written [%i]. A
    constant has no line and is written in its users as its value in lower case:
    [3], [1.5], [-inf], [nan], [true], [invalid]. A stack of constants has none
    either and is written as a list of them: [[1 2]]. A constant of a committed
    type is a cast of one: [cast 1.5 dtype=f32]. Lines are separated by
    newlines; the last is not ended.

    The argument is written as:
    - for a range, [slot=] its identity, an integer or a list, then [axis=] its
      axis type unless {!Ops.Axis_type.Loop}: [slot=0 axis=GLOBAL];
    - for a reduction, [op=] its operation and, unless [0], [pop=] the number of
      axes it reduces: [op=add pop=1];
    - for storage and variables, kernels, calls, natives, stages and programs, a
      pair per field in the order of {!Ops.param_arg}, {!Ops.kernel_info},
      {!Ops.call_info}, {!Ops.native}, {!Ops.stage_opts} and
      {!Ops.program_info}, without the fields equal to their defaults, but the
      first, which is always written for all but a call: [slot=0 dtype=f32],
      [name=test], [code=sqrt], [device=CPU], [global_size=[1 1 1]]. A bound
      variable's value is [val=], a float as the object [`ConstFloat(1.5)`]; a
      native's code is [code=], with [fmt=true] for {!Ops.Format} and [ins=true]
      for {!Ops.Instruction}, and nothing for {!Ops.Address}; a stage's [keep]
      is the booleans [removable], [broadcast] and [argument];
    - for a cast or a bitcast [dtype=], for a copy [device=], for a hardware
      index [name=], and for any other argument [arg=], then its value. An
      {!Op.After} of disjoint stores has the argument [true].

    A value is written as:
    - its name for a type under [dtype=], an address space, an axis type under
      [axis=] and an operation: [f32], [ALU], [GLOBAL], [add];
    - a boolean in lower case, a number as {!Dtype.pp_const} writes it, and a
      list as its items between brackets: [[1 2]];
    - a string as it is if it is a word, an ASCII letter or [_] followed by
      ASCII letters, digits and [_:.,+-], but [true], [false], [inf], [nan] and
      [invalid]; otherwise as {!Ops.pp_arg} writes it: ['a b'];
    - a node as [%i] if an earlier line holds it, otherwise as any other object;
    - any other object between backticks, as its printer writes it ({!Ops.pp},
      {!Ops.pp_arg}, {!Ops.pp_estimates}, {!Opt.pp}), an optimisation after
      [tinygrad.codegen.opt:] and a kernel's estimates after
      [tinygrad.renderer:]: [`dtypes.f16`],
      [`tinygrad.codegen.opt:Opt(op=OptOps.PADTO, axis=1, arg=32)`], [`None`].
      Its newlines are written as spaces and its backticks as [\x60]. *)

val render : ?color:bool -> Ops.t -> string
(** [render ~color root] is [root]'s graph as text: the nodes of
    {!Ops.toposort}[ ~calls:Enter root], in order. A [root] with no line of its
    own, a constant or a stack of constants, ends the text with a line of its
    own, [%n = ] and its value.

    Raises [Invalid_argument] on an integer that {!Bigint.to_string} refuses. *)

val render_nodes : ?color:bool -> Ops.t list -> string
(** [render_nodes ~color uops] is the text of the nodes [uops], in order.

    Raises [Not_found] if a source with a line is not among [uops], and
    [Invalid_argument] on an integer that {!Bigint.to_string} refuses. *)
