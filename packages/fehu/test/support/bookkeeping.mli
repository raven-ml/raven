(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** An episode's count, length and score in OCaml numbers.

    Kahan's sum follows its textbook steps, each operation rounded to
    float32, which is exact for a float32 [+] and [-] computed in float64:
    binary64 holds the exact result of a binary32 operation, which then
    rounds once. *)

val f32 : float -> float
(** [f32 x] is [x] rounded to float32:
    [Int32.float_of_bits (Int32.bits_of_float x)]. *)

type t = private {
  episode : int;
  length : int;  (** Rows of the episode so far. *)
  score : float;
  compensation : float;
  naive : float;  (** The plain float32 running sum, for covers. *)
}

val start : t
(** [start] is episode [0], before any row, everything [0]. *)

type row = {
  discount : float;  (** [0.] where terminated, [1.] elsewhere. *)
  last : bool;  (** Terminated or cut. *)
  cut : bool;  (** Truncated, or the length reached the limit. *)
  length : int;  (** [t.length + 1]. *)
  score : float;  (** Kahan's sum through this row, float32. *)
  naive : float;  (** The plain float32 sum through this row. *)
}

val step :
  limit:int option ->
  t ->
  reward:float ->
  terminated:bool ->
  truncated:bool ->
  row * t
(** [step ~limit t ~reward ~terminated ~truncated] is the row of one step and
    the bookkeeping after it. [reward] is a float32 value.
    - y = f32 (reward - compensation);
    - s' = f32 (score + y);
    - c' = f32 (f32 (s' - score) - y).

    [cut] is [truncated] or [limit = Some l] with [length + 1 >= l]. Where
    [last] holds, the next [t] is episode [episode + 1] at [start]'s length,
    score, compensation and naive sum. *)
