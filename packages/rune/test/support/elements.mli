(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Raw elements for tests of lowered operations.

    Each raw is a float's bits, an integer modulo its width or a boolean's low
    bit. A complex element takes two raws, the binary64 bits of its real and
    imaginary parts, even for complex64. *)

val numel : int array -> int
(** [numel shape] is the number of elements of [shape]. *)

val raws_of : Nx_array.Dtype.any -> int -> int
(** [raws_of dt n] is the number of raws for [n] elements of [dt]. *)

val value :
  ('v, 's) Nx.dtype -> int array -> int64 array -> ('v, 's, Nx.host) Nx.t
(** [value dt shape raws] builds the array from [raws] in row-major order. Float
    elements keep their bits, including signalling NaNs. *)

val int_ends : ('v, 's) Nx.dtype -> int64 * int64
(** [int_ends dt] gives the least and greatest values of integer dtype [dt] as
    raws. *)

val format : (float, 's) Nx.dtype -> int * int
(** [format dt] gives the exponent and fraction widths of [dt]. *)

(** The type for float classes. [Number] is a normal finite number. *)
type cls = Number | Zero | Inf | Nan | Subnormal

val float_class : (float, 's) Nx.dtype -> int64 -> cls
(** [float_class dt r] classifies the bits [r] in [dt]. *)

val negative : (float, 's) Nx.dtype -> int64 -> bool
(** [negative dt r] reads the sign bit of [r] in [dt]. *)

val among : 'a list -> 'a Windtrap.Gen.t
(** [among xs] chooses uniformly from [xs]. *)

val draw :
  spread:int -> cls Windtrap.Gen.t -> Nx_array.Dtype.any -> int64 Windtrap.Gen.t
(** [draw ~spread classes dt] draws one raw. Floats draw from [classes], falling
    back to [Number] for classes the format lacks. Normal exponents lie between
    [-spread] and [spread]. Integers draw their extremes, small values or
    arbitrary bits. *)

(** The type for the views read by lowered operations. *)
type view = Plain | Transposed | Flipped | Broadcast

val view_name : view -> string
(** [view_name v] names [v] in a failing case. *)

val base : view -> int array -> int array
(** [base v shape] is the source shape of [v] with result shape [shape].
    [Broadcast] reads one row even for a result with no rows. *)

val operand :
  ('v, 's) Nx.dtype ->
  view ->
  int array ->
  int64 array ->
  ('v, 's, Nx.host) Nx.t
(** [operand dt v shape raws] applies [v] to [value dt (base v shape) raws]. *)
