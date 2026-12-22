(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Maxima and minima by a constant.

    A maximum and a minimum are exact (rune.mli's Numerics), so a compiled one
    gives eager's bits: a NaN stays, and [-0.] is below [+0.]. *)

type float_type =
  | Float_type : (float, 's) Nx.dtype -> float_type
      (** The type for float data types. *)

val float_types : float_type list
(** [float_types] is every float data type. *)

val pp : Format.formatter -> float_type -> unit

val by_constants : ?subnormals:bool -> (module Nx.Devices) -> float_type -> unit
(** [by_constants s t] checks that maxima and minima by constants, compiled on
    [s]'s first device, give eager's bits on the host, the constant on either
    side: a scalar, one stretched along the operand, one of its shape, and an
    array the function captures, whose elements are data.

    The constants are the zeros, the infinities, numbers of both signs, two of
    which overflow a narrow type or vanish in it, and a NaN. The operand holds
    each constant, its neighbours and the type's ends, and every code of [t], or
    one in 257 of a type of 16 bits. [subnormals] (default [true]) is whether it
    holds [t]'s subnormals. *)
