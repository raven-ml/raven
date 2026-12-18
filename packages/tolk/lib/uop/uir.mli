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

    A line is [%i = op srcs args]: the node's position among the lines, from
    [0]; its operation in lower case, coloured ({!Helpers.colored}) if [color];
    its sources, then its argument as [key=value] pairs, all separated by
    spaces. A source with a line is written [%i]. A constant has no line and is
    written in its users, as is a stack of constants, as [[a b]]. Lines are
    separated by newlines; the last is not ended.

    A constant is written as its value in lower case: [3], [1.5], [-inf], [nan],
    [true], [invalid]. A constant of a committed type is a cast of one:
    [cast 1.5 dtype=f32].

    The argument is written as:
    - for a range, [slot=] its identity, an integer or a list, and [axis=] its
      axis type unless {!Ops.Axis_type.Loop}: [slot=0 axis=GLOBAL];
    - for a reduction, [op=] the operation in lower case and, unless [0], [pop=]
      the axes it reduces;
    - for storage and variables, kernels, calls, natives, stages and programs,
      one pair per field of the argument, in the order of {!Ops.param_arg},
      {!Ops.kernel_info}, {!Ops.call_info}, {!Ops.native}, {!Ops.stage_opts} and
      {!Ops.program_info}, leaving out each field equal to its default. The
      first field is always written, but a call's: [slot=0 dtype=f32],
      [name=test], [device=CPU], [code=sqrt], [global_size=[1 1 1]]. A bound
      variable's value is [val=], a float as the object [`ConstFloat(1.5)`]. A
      stage's [keep] is the booleans [removable], [broadcast] and [argument]; a
      native's code is [code], and [fmt=true] for {!Ops.Format};
    - for a cast or a bitcast [dtype=], for a copy [device=], for a hardware
      index [name=], and for any other argument [arg=], followed by its value.

    A value is written as:
    - a type, an address space and an operation by their names: [f32], [ALU],
      [add];
    - a boolean in lower case, a number as {!Dtype.pp_const} writes it, a list
      as its items between brackets: [[1 2]];
    - a string as it is if it is a word, an ASCII letter or [_] followed by
      ASCII letters, digits and [_:.,+-], other than [true], [false], [inf],
      [nan] and [invalid]; otherwise as {!Ops.pp_arg} writes it: ['a b'];
    - a node [%i] if an earlier line holds it, otherwise its {!Ops.pp} text;
    - an optimisation, a kernel's estimates, a type within a list, an axis type
      and any other object as its {!Ops.pp_arg} text, after the module tinygrad
      defines it in ([tinygrad.codegen.opt:Opt(...)],
      [tinygrad.renderer:Estimates(...)]) except for the types of [dtype.py] and
      [uop/ops.py], between backticks, its newlines written as spaces and its
      backticks as [\x60]. An {!Op.After} of disjoint stores has the argument
      [true]. *)

val render : ?color:bool -> Ops.t -> string
(** [render ~color root] writes [root]'s graph: the nodes of
    {!Ops.toposort}[ ~calls:Enter root], in order. A [root] with no line of its
    own, a constant or a stack of constants, ends the text with a line of its
    own, [%n = ] and its value. [color] defaults to [true]. *)

val render_nodes : ?color:bool -> Ops.t list -> string
(** [render_nodes ~color uops] writes the nodes [uops], in order. [color]
    defaults to [true].

    Raises [Not_found] if a source with a line is not among [uops]. *)
