(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

(** Operations as the operations a target has.

    Code generation lowers the operations a target lacks, and some it has, to
    cheaper ones: floor divisions to truncating ones, divisions by constants to
    multiplications and shifts, the {!Op.Threefry} hash to integer arithmetic,
    and comparisons, negations and fused multiply-adds to the forms renderers
    expect. A target states its operations as a set of {!Op.t}
    ({!Renderer.t.operations}). *)

(** {1:idiv Integer division} *)

val fast_idiv : Renderer.t -> Ops.t -> Bigint.t -> Ops.t option
(** [fast_idiv r x d] is [x] divided by the positive constant [d], rounding
    towards zero, as a multiplication and a right shift: [(x * m) >> s], for
    [x]'s values from [0] to its upper bound. It shifts the powers of two out of
    [d] first when the product would overflow [x]'s type, and otherwise computes
    in the next wider integer type if [r] supports it
    ({!Renderer.supported_dtypes}).

    Where [x] can be negative, one is added for a negative [x], and the product
    is made in 32 bits, or in [x]'s type if that is wider. If it doesn't fit,
    [m - 2^k] is multiplied instead, [k] being the bits of [m], and [x] added
    before the last shift: [(((x * (m - 2^k)) >> k) + x) >> (s - k)]. For an
    {!Dtype.Int32} that neither fits, the product is made in 64 bits if [r]
    supports them, and its high half is shifted in 32.

    It is zero if no magnitude of [x] reaches [d], and [None] if [d] is not
    positive, if [x] can be negative and [d] is a power of two that it reaches,
    or if no such computation fits, as none does a {!Dtype.Weak_int} that can be
    negative. *)

(** {1:threefry Threefry} *)

val threefry2x32 : Ops.t -> Ops.t -> Ops.t
(** [threefry2x32 x key] is the Threefry-2x32 hash of the {!Dtype.Uint64}
    counter [x] under [key], with 20 rounds, as 32-bit additions, rotations and
    exclusive ors: the two 32-bit words of the result, high word second, in a
    {!Dtype.Uint64}. *)

(** {1:patterns Patterns} *)

val pm_defined_shift : (unit, Ops.t) Ops.Pattern_matcher.t
(** [pm_defined_shift] rewrites a shift by a count whose bounds reach the width,
    or leave it, into operations that stay within it and compute what
    {!Ops.exec_alu} does. *)

val pm_defined_div_shift : (unit, Ops.t) Ops.Pattern_matcher.t
(** [pm_defined_div_shift] is {!pm_defined_shift}, and rewrites a signed
    division of the least value by -1, where the operands' bounds reach one,
    into one that stays clear of it and computes what {!Ops.exec_alu} does. *)

val simplifying_patterns : Op.Set.t -> (unit, Ops.t) Ops.Pattern_matcher.t
(** [simplifying_patterns ops] lowers, for a target with the operations [ops]:
    - a floor division ({!Op.Div}) of an integer by a power of two, read in the
      integer's type, to a right shift if [ops] has {!Op.Shr}, and any other to
      a truncating division ({!Op.Truncdiv}), corrected where the operands'
      signs can differ;
    - a floor remainder ({!Op.Mod}) of an integer by a power of two, read in the
      integer's type, to a mask if [ops] has {!Op.And}, and any other to a
      truncating remainder ({!Op.Truncmod}), corrected where the operands' signs
      can differ;
    - {!Op.Threefry} to {!threefry2x32} if [ops] lacks it.

    A divisor is never 0: code generation divides by 1 where one is
    ({!Codegen}).

    A division or remainder of a committed integer reads a weak constant divisor
    in the integer's type, here and in {!late_patterns}: on int8, a divisor of
    128 is [-128]. A constant divisor, factor or bound these rules read is an
    integer: a boolean, float or invalid one leaves its node as it is, here and
    in {!late_patterns}.

    A set equal to an earlier call's gives that call's matcher. *)

val late_patterns :
  fast_idiv:bool -> Op.Set.t -> (Renderer.t, Ops.t) Ops.Pattern_matcher.t
(** [late_patterns ~fast_idiv ops] rewrites, for a target with the operations
    [ops] and rendered by the context, where [fast_idiv] says that nothing after
    tolk makes a division by a constant cheaper:
    - a bitcast between a {!Dtype.Bool} and an {!Dtype.Int8} or {!Dtype.Uint8}
      to a conversion, since a boolean is whether its byte is not zero;
    - a minimum of a minimum against one value [c], or a maximum of a maximum,
      each a selection of its comparison's operands, to one selection, seen
      through a 16-bit float computed in {!Dtype.Float32}: each operand of the
      inner selection a widening of it, a constant it holds or a selection of
      such, and the result narrowed back. The selection is the inner one where
      it picks [c] where its comparison is false, at a tie or a NaN, or where
      the two pick alike, and otherwise the selection of the inner one's other
      operand [v] that picks [c] there, [where (v < c) v c] for minima and
      [where (c < v) v c] for maxima;
    - {!Op.Max} to a comparison and a selection if [ops] lacks it and has
      {!Op.Cmplt};
    - the conjunction of two negated booleans to the negated disjunction if
      [ops] has {!Op.Or};
    - a multiplication of an integer by a power of two, read modulo 2 to the
      integer's width, to a left shift if [ops] has {!Op.Shl}: the shift is
      below the width, as on int32 [x * 2^32] is [x * 0];
    - if [ops] has {!Op.Shr}, a truncating division of an integer by a power of
      two, read in the integer's type, to a right shift, rounding negative
      dividends up first; and, if [fast_idiv], a truncating division or
      remainder by any other constant with {!fast_idiv} where it applies;
    - if [fast_idiv], a truncating remainder of an integer [x] by such a power
      [c] to the low bits [x land (c - 1)] if [ops] has {!Op.And}, and where [x]
      can be negative to [((x + b) land (c - 1)) - b], [b] being what a division
      adds: [c - 1] for a negative [x], else [0]. Where no [x] reaches [c], it
      is [x];
    - if [fast_idiv], for a signed [x] and a constant [-c] other than its type's
      least value, a truncating [x rem -c] to [x rem c] and [x / -c] to
      [-(x / c)];
    - multiplications by [-1] to {!Op.Neg}, and additions of a negation to
      {!Op.Sub}, if [ops] has them;
    - if [ops] has {!Op.Cmplt}, negated comparisons of integers with constants
      to comparisons, unless the constant plus or minus one wraps, and
      [c1 < x && x < c2] to [x == c1 + 1] when it is the one integer between;
    - negated {!Op.Cmpeq} to {!Op.Cmpne} if [ops] has it;
    - if [ops] has {!Op.Fdiv}, reciprocals to a division of [1.0] and, if
      [fast_idiv], a float divided by a power of two to its product by the
      reciprocal, where its type holds it: both round one number.

    Arguments equal to those of an earlier call give that call's matcher. *)

val uncompiled_patterns : (unit, Ops.t) Ops.Pattern_matcher.t
(** [uncompiled_patterns] is what a C compiler folds and nothing does after tolk
    selects a kernel's instructions ({!Renderer.selects}). It rewrites:
    - the complement of a selection or a conversion of complements to the
      selection or the conversion of what they complement. A constant is the
      complement of its complement;
    - the maximum of a value and a maximum that has it as an operand to one
      maximum, of the same value;
    - the comparison of a constant with a selection of constants, or with the
      integer of a boolean, to the selection of the comparisons, which fold. An
      equality of integers needs one selected constant;
    - the conversion of a shift of wider lanes, by a constant below the narrower
      width, to the shift of the narrower lanes, where their low bits are the
      same;
    - an operation on vectors of constants to the stack of its lanes, which
      fold, a lane of the bits of a stack of scalars to the scalar's bits, and
      the lane of an operation on vectors of one lane to the operation of their
      lanes.

    Each result has the shape of the node it rewrites ({!Shape.in_shape_of}): a
    rule that reads a constant of lanes builds on the other operand, which may
    be a scalar. *)

val pm_select_max : (unit, Ops.t) Ops.Pattern_matcher.t
(** [pm_select_max] rewrites [max a b] to [where (a < b) b a], and the
    complement of the greatest of two integers' complements to the least of
    them, [where (b < a) b a]: the forms instructions for a maximum and a
    minimum are selected from ({!Selection.val-extremum}). A complement whose
    lanes are its constants' alone stays. Run it top down: a complement must be
    met before the maximum under it.

    A rewrite of comparisons takes such a selection apart, and computes twice
    one whose value something else reads. So it runs after them. *)
