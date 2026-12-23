(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

(** Symbolic simplification for code generation.

    {!sym} extends {!Shape.val-symbolic} with the rewrites of loads, stores and
    reductions that code generation relies on, and with reasoning on the
    conditions that gate values ({!pm_simplify_valid}). Its rewrites keep values
    as {!Shape.val-symbolic}'s do, except that it computes every float power as
    [exp2 (y * log2 x)] ({!Transcendental.xpow}). *)

(** {1:valid Conditions} *)

val uop_given_valid : ?try_simplex:bool -> Ops.t -> Ops.t -> Ops.t
(** [uop_given_valid valid u] is [u] simplified with {!Shape.val-symbolic},
    knowing that the boolean [valid] holds. Each clause of the conjunction
    [valid] that bounds an integer expression [e], [e < x] or [not (e < x)] for
    any integer [x], read at its bounds, and [c < e] or [not (c < e)] for a
    constant [c], is assumed by replacing [e] with a variable of those bounds.
    Where [e] is a signed integer's bits as an unsigned one's and [x] a signed
    value, the signed integer is replaced by a variable from [0] too. With
    [try_simplex] (default [true]), a clause stating that a sum, which does not
    wrap, of irreducible terms other than constants is at least [1] also tries
    each term at least [1] in turn, and keeps the result they all agree on. A
    loop's range stays as it is, its bound included: a loop is one loop wherever
    it is read, and a clause assumed in the bound, or the bound simplified, in
    [u] alone would make another. The result has [u]'s values wherever [valid]
    holds. *)

val simplify_valid : Ops.t -> Ops.t option
(** [simplify_valid valid] is the conjunction [valid] with each clause
    simplified knowing that the clauses before it hold ({!uop_given_valid}),
    after removing duplicates and ordering the clauses so that one whose
    expression others depend on, then one of tighter bounds, comes first. It is
    [None] if nothing changes or [valid] involves an {!Op.Index} or an
    {!Op.Load}: a load in a clause runs whatever the others, so it keeps its own
    gate. *)

val pm_simplify_valid : (unit, Ops.t) Ops.Pattern_matcher.t
(** [pm_simplify_valid] simplifies each boolean conjunction with
    {!simplify_valid}, and the weak integer value of each gate knowing its
    condition holds ({!uop_given_valid}, without [try_simplex]) when it involves
    no {!Op.Index} and no {!Op.Load}: a load in the value runs whatever the
    condition, so it keeps its own gate. *)

val pm_drop_and_clauses : (unit, Ops.t) Ops.Pattern_matcher.t
(** [pm_drop_and_clauses] drops from each gate's condition the clauses that run
    in ranges, none of them the gated value's. A clause that runs in no range,
    as one on a loaded index, stays. *)

val pm_move_where_on_load : (unit, Ops.t) Ops.Pattern_matcher.t
(** [pm_move_where_on_load] moves the condition of a selection between a value
    and the constant [0] into the gate of the load the value reads, when the
    value is the load's index under casts and maxima with a positive zero.

    A clause the index already requires is dropped. A clause moves when it is
    not constant, runs in no range the index lacks and reads no other
    {!Op.Index}; the others stay in the selection. The gate's clauses stand in
    one order whatever the order the condition and the index state them in, so
    two loads of one element under one gate are one node. A gated load reads
    [+0.] where its gate fails, which the casts and maxima keep, so the [0] must
    be a positive zero of the value's type ({!Dtype.is_pos_zero}). A selection
    of [-0.] moves only for a type without a negative zero. *)

val pm_idle_stores : (unit, Ops.t) Ops.Pattern_matcher.t
(** [pm_idle_stores] has each sink, {!Op.End} and {!Op.After} that follows a
    store of a kernel that writes nothing, which folds to an {!Op.After} of a
    no-op, or a group of them ({!Ops.group}), follow the effects before those
    stores instead. What the store read, nothing reads, and in a loop it would
    leave the loop open. An {!Op.End} of nothing is a no-op, and an {!Op.After}
    of nothing its value.

    In a schedule, where such a store has read a state, what follows it must
    wait for the state. *)

val pm_clean_up_group_sink : (unit, Ops.t) Ops.Pattern_matcher.t
(** [pm_clean_up_group_sink] splices into each sink the sources of its
    {!Op.Noop}, {!Op.Stack}, {!Op.Sink} and {!Op.After} sources. *)

val sym : (unit, Ops.t) Ops.Pattern_matcher.t
(** [sym] is {!Shape.val-symbolic} and {!pm_simplify_valid}, followed by:

    - {b powers}: a float {!Op.Pow} is computed from [exp2] and [log2]
      ({!Transcendental.xpow}), and an integer one by repeated squaring
      ({!Transcendental.xpow_int});
    - {b stores}: storing to an index what a load from that index reads does
      nothing; storing [where g alt (load index)] stores [alt] where [g] holds,
      and [where g (load index) alt] where it does not; storing {!Ops.invalid}
      does nothing, and storing a gated value stores it where its gate holds;
    - {b reductions}: the factors of an integer reduced product that do not
      depend on the reduction's ranges move out of a sum, and out of a signed
      maximum when they are non-negative and no product wraps; a maximum over a
      range that may be empty is its identity where the range is empty;
    - {b terms}: a weak integer [(x + y) * c] is [x * c + y * c]: weak integers
      do not wrap;

    then cleans up groups and sinks ({!pm_clean_up_group_sink}). Its work on a
    chain of [n] selections is linear in [n], also where they share one
    condition, read from memory or not. *)
