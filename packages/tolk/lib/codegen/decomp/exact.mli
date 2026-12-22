(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Division and square roots from a processor's seeds.

    No instruction of a GPU divides integers, or rounds a float quotient or a
    square root once. A GPU has estimates of [1 / x] and [1 / sqrt x], the
    {!Renderer.seeds}, and multiply-adds rounded once ({!Op.Mulacc}). {!lower}
    computes from them what IEEE 754 states: the exact quotient or root, rounded
    once to the nearest float, ties to even, subnormals kept, and its values at
    zeros, infinities and NaNs. Which NaN a result is, is unspecified.

    An {e ordinary} operand is one at which {!Renderer.seeds} bounds the error:
    its exponent is far from both ends of its type's range. Ordinary operands
    take a short sequence of multiply-adds. The others, zeros among them, take
    the same sequence on scaled operands, in a branch: a loop of one trip or
    none ({!Op.Range}).

    The target must keep subnormals, as operands and as results, in products and
    multiply-adds of {!Dtype.Float32} and {!Dtype.Float64}, and for a root in
    comparisons. An Apple GPU takes those of {!Dtype.Float32} for zeros, so this
    module can't divide its floats.

    An integer quotient, rounded towards zero, is an estimate from the seed of
    the divisor's reciprocal, corrected by the remainder it leaves. *)

val lower : Renderer.seeds -> Ops.t -> Ops.t
(** [lower seeds sink] is the kernel [sink] with each {!Op.Fdiv} and {!Op.Sqrt}
    and each {!Op.Truncdiv} and {!Op.Truncmod}, of scalars, computed from
    [seeds]. The least integer divided by [-1] is itself, with the remainder
    [0]. A quotient or a remainder by [0] is any integer. A float narrower than
    a {!Dtype.Float32} is computed in one and rounded from there, which gives
    the same float as one rounding.

    It is for a lowered kernel, whose loops are not chained yet
    ({!Linearizer.add_control_flow}) and whose reciprocals are quotients, as
    {!Decomp_op.late_patterns} makes them: an {!Op.Recip} stays.

    Raises [Invalid_argument] if [sink] divides vectors or takes their roots. *)
