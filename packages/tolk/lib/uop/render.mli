(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

(** Nodes as expressions.

    {!render} writes the value a node computes as a one-line expression, which
    diagnostics and kernel names print for indices and sizes. {!Uir} writes a
    graph one node a line, and {!Ops.pp} a node as the calls that build it. *)

val render : ?simplify:bool -> Ops.t -> string
(** [render ~simplify u] is [u] written as an expression, after
    {!Shape.simplify} if [simplify] (default [true]). Each node is written from
    its sources:
    - a {!Op.Param}, {!Op.Buffer} or {!Op.Alloc} is its name, or [p], [b] or [a]
      followed by its slot if it has none, and an {!Op.Extern} is [e] followed
      by its slot;
    - an {!Op.After} is its first source, and an {!Op.Special} its name;
    - a {!Op.Range} is [r] followed by {!Ops.range_str}, and an unbounded loop,
      of type {!Dtype.Void}, is [loop] followed by the first part of its
      identity;
    - a constant, or a cast of one, is its value as {!Dtype.pp_const} writes it:
      [3], [1.5], [True], [Invalid];
    - any other cast is the type's name in parentheses before its operand:
      [(float)(x)];
    - {!Op.Neg}, {!Op.Recip}, {!Op.Max}, {!Op.Mulacc}, {!Op.Where},
      {!Op.Truncdiv} and {!Op.Truncmod} are [(-x)], [(1/x)], [max(x, y)],
      [(x*y+z)], [(x if c else y)], [truncdiv(x, y)] and [truncmod(x, y)];
    - a movement is its source followed by [.reshape], [.expand], [.pad],
      [.shrink] or [.permute] and its argument as a tuple: [(4,8)],
      [((0, 2),(1, 3))], [(1, 0)]; each size is written as {!Shape.simplify}
      leaves it, whatever [simplify];
    - {!Op.Add}, {!Op.Sub}, {!Op.Mul}, {!Op.Div}, {!Op.Mod}, {!Op.Shl},
      {!Op.Shr}, {!Op.And}, {!Op.Or}, {!Op.Xor}, {!Op.Cmplt}, {!Op.Cmpne} and
      {!Op.Cmpeq} are [+], [-], [*], [//], [%], [<<], [>>], [&], [|], [^], [<],
      [!=] and [==] between their operands, in parentheses. An operand written
      with one of these operators, but a comparison, loses its own parentheses
      where precedence makes them redundant: from the tightest, [* // %], then
      [+ -], [<< >>], [&], [^] and [|]; any other operand keeps its text.
      Operations of equal precedence associate to the left, so [(a+b)+c] is
      [(a+b+c)] and [a-(b+c)] keeps its parentheses. A comparison keeps its
      operands' parentheses, and its own within any operation;
    - an {!Op.Index} or an {!Op.Stage} is each source after the first between
      brackets, without their outer parentheses: [[i][j]];
    - a load through an index is the indexed storage followed by the index:
      [buf[i]], and [(buf[i] if g else alt)] when guarded by [g];
    - a stack is its sources between braces, separated by commas: [{a,b}];
    - any other node is written as {!Ops.pp} prints it.

    Raises what {!Shape.simplify} raises, on [u] if [simplify] and on a
    movement's sizes always. Raises [Invalid_argument] on a movement one of
    whose sizes is a float, an invalid value or an integer beyond [int]'s range,
    on a permutation whose axis is a node that does not simplify to an integer,
    and on an integer that {!Bigint.to_string} refuses. *)

val srender : Ops.sint -> string
(** [srender s] is an integer [s] in decimal, and a node [s] as {!render} writes
    it. *)
