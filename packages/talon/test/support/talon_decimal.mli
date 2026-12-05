(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Exact decimals of floats, the references talon's suites check its float text
    against.

    The C library's printf does not write a float's digits the same on every
    system: under mingw-w64, msvcrt's keeps 17 digits and rounds from those. A
    decimal [(d, e)] is the natural of digits [d], most significant first, times
    10{^ [e]}, without leading or trailing zero; zero is [("", 0)]. *)

val normalize : string -> int -> string * int
(** [normalize d e] is the decimal of the digits [d], perhaps with leading or
    trailing zeros, times 10{^ [e]}. *)

val dyadic : int -> int -> string * int
(** [dyadic n k] is the decimal of [n] × 2{^ [k]}, for [n] at least [0]. *)

val decimal : float -> string * int
(** [decimal x] is the decimal of [|x|], [x] finite. *)

val decimal_of_text : string -> string * int
(** [decimal_of_text s] is the decimal the unsigned text [s] writes, as
    [12.5e-3]. *)

val compare_decimal : string * int -> string * int -> int
(** [compare_decimal a b] orders decimals by value. *)

val increment : string -> string
(** [increment d] is the decimal digits [d] plus one, as long as [d] unless all
    nines. *)

val format_e : int -> bool -> string * int -> string
(** [format_e p negative x] is C's [%.*e] with [p] digits after the point of the
    decimal [x], negative if [negative], rounded once, to nearest, ties to even.
*)

val format_f : int -> bool -> string * int -> string
(** [format_f p negative x] is C's [%.*f] with [p] digits after the point of the
    decimal [x], negative if [negative], rounded once, to nearest, ties to even.
*)
