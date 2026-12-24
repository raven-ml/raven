(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

(** Emulated data types.

    A target that lacks a data type computes with another one.

    - A 64-bit integer ({!Dtype.Int64}, {!Dtype.Uint64}) is two 32-bit words,
      low first, of {!Dtype.Int32} or {!Dtype.Uint32}. Its storage holds twice
      as many words, and its operations are built from 32-bit ones. A float
      converts to it towards zero, and it converts to a float with one rounding.
    - A narrow float ({!Dtype.Float16}, {!Dtype.Bfloat16} and the 8-bit floats)
      is stored in its own format, as the unsigned integer of its width, and
      computed with as a {!Dtype.Float32}: a load converts it up, a store
      converts it down ({!f2f}). A cast to it rounds its source to it, once; a
      source more precise than a {!Dtype.Float32} reaches one rounded to odd. An
      operation on it computes in {!Dtype.Float32}, and its result is rounded to
      the narrow float only where a store converts it down: a later operation,
      or a cast of it to another type, reads the unrounded value. A copy or a
      selection keeps the stored bits. A bit reinterpretation of it as the
      unsigned integer of its storage reads the stored bits, and one from that
      integer writes them.

    The conversions are IEEE's: one rounding, to nearest with ties to even,
    gradual underflow, and infinities and NaNs kept where the format has them; a
    value past the greatest finite one converts as {!f2f} states.

    A type is emulated when the target does not support it
    ({!Renderer.supported_dtypes}). *)

(** {1:floats Float conversion} *)

val f2f : Ops.t -> Dtype.t -> Dtype.t -> Ops.t
(** [f2f v fr to_] converts between a narrow float and {!Dtype.Float32}, [v]
    being the bits of a float of type [fr], as the unsigned integer of its
    width:
    - widening to {!Dtype.Float32}, it is the value [v] encodes, subnormals
      included;
    - narrowing from {!Dtype.Float32}, it is the bits, as the unsigned integer
      of [to_]'s width, of the value [v] encodes rounded to [to_]'s precision,
      to nearest with ties to even, into a subnormal below [to_]'s least normal.
      A value that rounds past [to_]'s greatest finite value, and an infinity,
      is the infinity of a format that has one. In a format without one, it is
      the greatest finite value of the same sign, but for an infinity in an
      [fnuz] format, which is its NaN.

    A NaN stays a NaN, and a quiet one stays quiet; a NaN narrows to the NaN of
    its sign where the format has two; an [fnuz] format has one NaN, and no
    negative zero.

    Raises [Invalid_argument] unless one of [fr] and [to_] is {!Dtype.Float32}
    and the other a narrower float. *)

val exact : Ops.t -> Dtype.t -> bool
(** [exact x dt] is [true] iff [x] is a bool, or an integer whose bounds
    ({!Ops.vmin}, {!Ops.vmax}) lie within [2{^p}], [p] being the float [dt]'s
    precision, its implicit bit included: then every value of [x] is exact in
    [dt], and casting it rounds nothing.

    Raises [Invalid_argument] unless [dt] is a float. *)

val narrow : Ops.t -> Dtype.t -> Ops.t
(** [narrow x dt] is [x] cast to [dt], but where [x] is more precise than [dt]:
    a {!Dtype.Float32} from a {!Dtype.Float64} or an integer of 32 or 64 bits
    whose bounds ({!Ops.vmin}, {!Ops.vmax}) do not lie within [2{^24}], or a
    {!Dtype.Float64} from an integer of 64 bits whose bounds do not lie within
    [2{^53}]. Then it is [x] rounded to odd, towards zero with the last bit set
    if bits were dropped, so that a float of at least two bits less precision
    rounded to nearest from it is [x] rounded to nearest once: a narrow float
    from a float32, a float32 from a double.

    It needs only that the target's conversion to [dt] lands on one of the two
    values of [dt] around [x], as C11 6.3.1.4p2 and 6.3.1.5p1 promise. *)

val pm_through_float32 : Dtype.t list -> (unit, Ops.t) Ops.Pattern_matcher.t
(** [pm_through_float32 dts] converts between a narrow float of [dts] and any
    type but {!Dtype.Float32} through a {!Dtype.Float32}, rounding once
    ({!narrow}). *)

val create_non_native_float_pats :
  ?casting:bool -> Dtype.t list -> (unit, Ops.t) Ops.Pattern_matcher.t
(** [create_non_native_float_pats ~casting dts] computes each operation but
    {!Op.Where} on a float of [dts] in float32, rounding its result back, and,
    if [casting] (the default), each conversion between one and another type but
    float32 through a float32, rounding once. *)

val pm_manual_bf16_cast : (unit, Ops.t) Ops.Pattern_matcher.t
(** [pm_manual_bf16_cast] converts between float32 and {!Dtype.Bfloat16} by
    integer operations on their bits, to the nearest, ties to even. *)

(** {1:passes Passes} *)

val computes : Renderer.t -> Dtype.t list
(** [computes r] is the data types of {!Dtype.all}, in order, that [r]'s target
    computes: those it supports ({!Renderer.supported_dtypes}), and those
    {!pm_dtype_decomps} emulates where it lacks them, the 8-bit floats,
    {!Dtype.Bfloat16}, {!Dtype.Float16}, {!Dtype.Int64} and {!Dtype.Uint64}. *)

val emulates : Renderer.t -> Dtype.t -> bool
(** [emulates r dt] is [true] iff code generation for [r]'s target emulates
    [dt]: [dt] is a narrow float or a 64-bit integer, and [r] does not support
    it ({!Renderer.supported_dtypes}), an unsigned 64-bit integer where it does
    not support the signed one that emulates it. *)

val pm_dtype_decomps : (Renderer.t, Ops.t) Ops.Pattern_matcher.t
(** [pm_dtype_decomps] rewrites a kernel's {!Op.Sink}, given the target's
    renderer, to emulate the narrow floats and 64-bit integers the kernel uses
    and the target lacks ({!emulates}), in the promotion order of their types
    ({!Dtype.compare}). Unsigned 64-bit integers are emulated with signed ones.
    Where a float's cast to a 64-bit integer is defined, its emulation converts
    no float to an integer type that cannot hold it, which C leaves undefined.

    Raises [Invalid_argument] if a 64-bit integer variable must be emulated. *)
