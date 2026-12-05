(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Decimal digits of floats, the same on every system.

    {b Internal module.} A finite float's value is an exact decimal. These
    functions compute with that decimal in integers. Each float operation they
    perform is exact: [frexp], [ldexp], [fmod], and a subtraction and a division
    whose results are integers below 2{^ 53}. So the digits are the same on
    every system and under js_of_ocaml. Each returns a pair [(d, e)] of the
    digits [d] of a decimal, without leading or trailing zeros, and the exponent
    [e] of its last digit, so that the decimal is [d] × 10{^ [e]}. [("15", -1)]
    is 1.5 and [("12", 3)] is 12000. Zero is [("0", 0)].

    They read [|x|]. The caller writes the sign, NaN and the infinities as its
    format wants, and takes the sign from [Float.sign_bit x] rather than from
    [x < 0.], so that [-0.] keeps its sign. [decimals 2 (-0.001)] is [("0", 0)],
    which C's [%.2f] writes [-0.00].

    Every function raises [Invalid_argument] if [x] is NaN or infinite. *)

val significant : int -> float -> string * int
(** [significant n x] is [|x|] rounded to [n] significant digits, to nearest,
    ties to even. [significant 3 135.5625] is [("136", 0)] and
    [significant 2 0.125] is [("12", -2)].

    Raises [Invalid_argument] if [n < 1]. *)

val decimals : int -> float -> string * int
(** [decimals n x] is [|x|] rounded to a multiple of 10{^ -[n]}, to nearest,
    ties to even. [decimals 2 0.125] is [("12", -2)] and [decimals 0 0.5] is
    [("0", 0)]. [n] may be negative: [decimals (-2) 1250.] is [("12", 2)]. *)
