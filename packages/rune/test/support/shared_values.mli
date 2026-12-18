(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** A float sum that two results of one compiled call read.

    A compiled call reads one value as each reader of an eager array does: the
    same bits (rune.mli's Numerics). Each case computes [v], a float64 sum of
    [n] terms, and two results that an exact relation ties through [v], such as
    [v + Σy] and [2 v], [y] zeros. The terms are drawn of every magnitude from
    [1] to [2{^ 60}], in pairs of opposite signs, so their exact sum is [0] and
    a computed [v] is its rounding error, whose bits depend on the order the
    terms are added in: two readers that each computed [v] in their own order
    would break the relation. The sum of the [Σy] beside [v] puts a second
    reduction in one reader. *)

(** The type for the results read through [v]:
    - [Twice]: [v + Σy] and [2 v];
    - [Signed]: [v + Σy] and the {!Rune.switch} on [v > 0] between [-1] and [1];
    - [Square]: the value of [0.5 v²] plus [Σy], and its gradient's first
      element, [v];
    - [Relu]: the value of [Nx.maximum v 0] plus [Σy], and its gradient's first
      element, [1] exactly where [v > 0];
    - [Iterated]: [Twice]'s, returned by an {!Rune.iterate}'s step that runs
      twice;
    - [Positions]: [Twice]'s, [v] a sum of terms computed from positions alone,
      of many magnitudes and both signs, the drawn terms read by neither result
      but through a product with [0];
    - [Position_rows]: [Positions]', with 4 rows of [n] terms, [v] a sum per
      row. *)
type form =
  | Twice
  | Signed
  | Square
  | Relu
  | Iterated
  | Positions
  | Position_rows

type t = { form : form; n : int; siblings : int; seed : int }
(** The type for cases: [v] sums [n] terms, [y] has [siblings] elements, and
    [seed] draws the terms. *)

val pp : Format.formatter -> t -> unit

val gen : t Windtrap.Gen.t
(** [gen] draws every form, at [n] of 2, 3, 63, 64, 65, 360, 361 and 4096,
    beside a sum of 100 or 4096 terms. *)

val examples : t list
(** [examples] holds each form at 4096 terms beside a sum of 100, and at 64
    beside 4096. *)

val law : (module Nx.Devices) -> t -> unit
(** [law s] is the law that each case's results, compiled on [s]'s first device,
    hold their relation bit for bit. The function of each form is compiled once
    per [law s], so the cases of one shape share a program. *)
