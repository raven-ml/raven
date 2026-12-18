(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Tangents, parts and transposes of scalar programs.

    A {e derivative} ({!t}) of a scalar program ([Nx_kernel.Prog.t]) is the
    program's outputs and their tangents, as expressions over one run of
    operands: the program's, then the tangents of those that have one, in the
    order of the operands, then the {e extra} operands. A tangent is [None] for
    zero. Only a float or complex expression has one. Every output and operand
    index given to a derivative must be one it has.

    Each kind's tangent is its derivative applied to its operands' tangents
    ({!Nx_kernel.Prog.type-unary} and its siblings). At its kinks, [Abs] at a
    zero of either sign passes the tangent. Tied operands of [Maximum] and
    [Minimum] take half of each tangent, and a NaN operand takes neither. A real
    [Sign], [Floor], [Ceil], [Round], [Trunc], the comparisons and [Bitcast]
    have no tangent. [Pow]'s tangent along its base is zero where its exponent
    is zero, and along its exponent where its base is zero. *)

module P := Nx_kernel.Prog
module D := Nx_array.Dtype

type t
(** The type for derivatives. *)

val derivative : P.t -> tangents:bool array -> extra:D.any array -> t
(** [derivative p ~tangents ~extra] is the derivative of [p]. Operand [i] of [p]
    has a tangent where [tangents.(i)] holds and its dtype is {!tangible}.
    [extra] gives the extra operands' dtypes. [tangents] must have one element
    per operand of [p]. *)

val outputs : t -> int
(** [outputs d] is the number of outputs of [d]'s program. *)

val value : t -> int -> P.E.any
(** [value d k] is output [k]. *)

val tangent : t -> int -> P.E.any option
(** [tangent d k] is the tangent of output [k], [None] for zero. *)

val extra : t -> P.E.any list
(** [extra d] is the extra operands, in order. *)

val program : t -> outs:P.E.any array -> P.t
(** [program d ~outs] is the program of [outs] over [d]'s operands
    ({!Nx_kernel.Prog.of_exprs}). *)

(** {1:nodes Expressions} *)

val dtype : P.E.any -> D.any
val const : D.any -> float -> P.E.any

val cast : D.any -> P.E.any -> P.E.any
(** [cast dt x] is [x] in [dt], [x] itself where it is of [dt]. *)

val mul : P.E.any -> P.E.any -> P.E.any
val sub : P.E.any -> P.E.any -> P.E.any
val exp : P.E.any -> P.E.any
val equal : P.E.any -> P.E.any -> P.E.any
val where : P.E.any -> P.E.any -> P.E.any -> P.E.any

val tangible : D.any -> bool
(** [tangible dt] is [true] iff [dt] is a float or complex dtype. *)

val same_coordinates : D.any -> D.any -> bool
(** [same_coordinates a b] is [true] iff one of [a] and [b] is a complex dtype
    and the other that of its parts, so that a bitcast between them is
    linear. *)

val identity : D.any -> P.t
(** [identity dt] is the program whose one output is its one operand, of
    [dt] ({!Nx_kernel.Prog.is_identity}), as nx's reductions of one array
    take it. It is made once per dtype: a call that finds it allocates
    nothing. *)

(** {1:parts Parts of programs} *)

val depends : P.t -> bool array -> bool array
(** [depends p reads] is, for each node of [p], whether it reads, through the
    nodes it is made of, an operand [j] with [reads.(j)]. *)

val positions : bool array -> int array
(** [positions flags] is each [j] with [flags.(j)], in order. *)

val reads : P.t -> outs:int array -> int array
(** [reads p ~outs] is the operands of [p] that one of the outputs [outs] reads,
    in order. *)

val prune : P.t -> loads:int array -> outs:int array -> P.t
(** [prune p ~loads ~outs] is [p]'s outputs [outs] over its operands [loads],
    each in the order given.

    Raises [Invalid_argument] if one of [outs] reads another operand. *)

(** {1:transposes Transposes}

    A program is {e linear} in some of its operands, the others {e fixed}, if
    each output is a sum of products of a value computed from the fixed operands
    alone by one of the linear operands. Its transpose maps a cotangent [w_k] of
    each output [y_k] to a cotangent [u_j] of each such operand [x_j], such that
    [Σ_k <w_k, y_k> = Σ_j <u_j, x_j>] in the pairing [<a, b> = Re (a b)],
    unconjugated on complex numbers. A node of the fixed operands alone is
    computed again in the transpose. *)

exception Nonlinear of string
(** Raised with the kind, as {!Nx.Prim.kind} names it, of the node that applies
    a nonlinear function to a linear operand, as ["Exp"]. *)

val transpose :
  P.t ->
  linear:bool array ->
  cts:(int * D.any * bool) array ->
  (int * int) list * P.t option * bool array
(** [transpose p ~linear ~cts] is the transpose of [p] in its operands [j] with
    [linear.(j)]: [(given, program, received)]. [given] is each linear operand
    whose contribution is a cotangent [(k, dt, true)] of [cts] as it stands,
    with that cotangent's position. [received] is for each operand of [p]
    whether it is linear and receives another contribution. The program's
    operands are [p]'s fixed operands, in order, then each cotangent
    [(k, dt, _)] of [cts], of output [k] in the dtype [dt], in order, cast into
    output [k]'s dtype. Its outputs are the contributions [received] marks, in
    order. The program is [None] where it marks none. A node's cotangent is the
    sum of its contributions in the order they come, with no zero before the
    first; the branch of a [Where] its condition does not take receives [+0].

    Raises {!Nonlinear} if a node that a cotangent of [cts] reaches is not
    linear in those operands. *)
