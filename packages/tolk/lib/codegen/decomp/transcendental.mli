(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

(** Transcendental functions as arithmetic.

    A target without instructions for [exp2], [log2], [sin] or [sqrt] computes
    them from additions, multiplications, comparisons, selections, casts and bit
    reinterpretations. The functions below build those computations as nodes:
    polynomial approximations on a reduced argument, with the reduction and the
    reconstruction done on the bits of the floating-point representation.

    [exp2], [log2] and [sin] are defined in {!Dtype.Float32} and
    {!Dtype.Float64}. They return IEEE's special values at infinities, NaNs and
    zeros, and the sine of a zero is that zero, its sign kept. Elsewhere each
    result, but for {!exp2_from}'s, is within one unit in the last place of the
    correctly rounded one: at most one value of its type away from it, on the
    ordered line of the type's values. The other floats compute them in
    {!Dtype.Float32} and round once ({!val-patterns}), which keeps them within
    one unit too.

    {b Errors.} A function given a node of another type than it is defined for
    raises [Invalid_argument]. *)

(** {1:bits Bit manipulation} *)

val exponent_bias : Dtype.t -> int
(** [exponent_bias dt] is the bias of the exponent field of the float [dt]:
    [2]{^ [e-1]}[ - 1] for [e] exponent bits ({!Dtype.finfo}), and one more for
    {!Dtype.Fp8e4m3fnuz} and {!Dtype.Fp8e5m2fnuz}.

    Raises [Invalid_argument] if [dt] is not in {!Dtype.floats}. *)

val shl : Ops.t -> int -> Ops.t
(** [shl x n] is [x * 2]{^ [n]}: [x] shifted left by [n] bits if [x] is an
    integer.

    Raises [Invalid_argument] if [n] is negative. *)

val shr : Ops.t -> int -> Ops.t
(** [shr x n] is [x // 2]{^ [n]}, the division rounding towards negative
    infinity: [x] shifted right by [n] bits if [x] is an integer. The divisor
    [2]{^ [n]} is read in [x]'s type, so at [n] one below a signed type's width
    it is [-2]{^ [n]}. For a float, the quotient is rounded in [x]'s type before
    it is floored, so a negative one that underflows to [-0.] gives [-0.].

    Raises [Invalid_argument] if [n] is negative. *)

(** {1:functions Functions} *)

val xsin : ?fast:bool -> ?switch_over:float -> Ops.t -> Ops.t
(** [xsin ~fast ~switch_over d] is the sine of [d], NaN at infinities and NaN.
    Angles below [switch_over] (default [30.], at most [39800.]) in magnitude
    are reduced by subtracting [pi/2]'s multiple in parts, which is precise
    while that multiple is small, and larger ones by multiplying their mantissa
    by the bits of [1/(2pi)] at their exponent, precise at any magnitude. [fast]
    (default [false]) assumes every angle is below [switch_over] and builds only
    the first. It holds when [d]'s bounds ({!Ops.vmin}, {!Ops.vmax}) lie below
    [switch_over] in magnitude. *)

val xexp2 : fused:bool -> Ops.t -> Ops.t
(** [xexp2 ~fused d] is [2]{^ [d]}: [inf] where it overflows [d]'s type, [0]
    where it underflows past the subnormals, and NaN at NaN. [fused] computes
    its polynomial by {!Op.Mulacc}s: fewer operations, nearer the power. *)

val exp2_from : (Ops.t -> Ops.t) -> Ops.t -> Ops.t
(** [exp2_from estimate d] is {!xexp2} of [d] for a {!Dtype.Float32} [d], but
    within 2 units in the last place, computed from [estimate], a processor's
    ({!Renderer.seeds}). It is exact where [d] is a whole number. *)

val xlog2 : Ops.t -> Ops.t
(** [xlog2 d] is the base-2 logarithm of [d], subnormals included: [inf] at
    [inf], [-inf] at both zeros, and NaN below zero and at NaN. *)

val xpow : Ops.t -> Ops.t -> Ops.t
(** [xpow base exponent] is [base] to the power [exponent], computed as
    [exp2 (exponent * log2 |base|)]. A negative [base] gives NaN for an exponent
    that is not an integer, except for [-inf], and the result's sign follows the
    exponent's parity otherwise: an infinite exponent is an even integer, as
    every float past its type's precision is. Any [base] to the power [0] is
    [1], NaN and infinities included. [-0] counts as [0]. An infinite power of
    [1] or [-1] is NaN, as is a NaN power of [1]. *)

val xpow_int : Ops.t -> Ops.t -> Dtype.t -> Ops.t option
(** [xpow_int base exponent dt] is [base] to the power [exponent] in the integer
    type [dt], wrapping at its width as repeated products do. A negative
    [exponent] gives [0], but [1] for a [base] of [1], and [-1] or [1] by the
    exponent's parity for [-1] in a signed [dt]. It is [None] if [dt] is not in
    {!Dtype.ints}.

    Raises [Invalid_argument] if [exponent] is a weak expression whose bounds no
    64-bit integer type holds ({!Ops.fits_no_int}): compiled code would compute
    it wrapped, and a power reads every bit of its exponent, so a wrong exponent
    is a wrong value. A literal exponent is exact at any size. *)

(** {1:patterns Rewriting} *)

val patterns : Op.Set.t -> (unit, Ops.t) Ops.Pattern_matcher.t
(** [patterns ops] rewrites each {!Op.Exp2}, {!Op.Log2} and {!Op.Sin} whose
    operation is not in [ops] to {!xexp2}, [fused] where {!Op.Mulacc} is in
    [ops], {!xlog2} and {!xsin}. On the other floats, {!Dtype.Float16},
    {!Dtype.Bfloat16} and the 8-bit ones, the operation is computed in
    {!Dtype.Float32} and cast back. An {!Op.Sqrt} under the same condition
    becomes [xpow d 0.5].

    Arguments equal to those of an earlier call give that call's matcher. *)
