(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** What the instructions of a GPU compute, against rules written by hand.

    A rule computes on the bits of an instruction's sources, each in the low
    ones of 64. *)

open Tolk

(** {1:bits Bits} *)

val low : int64 -> int64
(** [low x] is the low 32 bits of [x], and [high x] the high ones. *)

val high : int64 -> int64

val on_high : int64 -> int64
(** [on_high x] is [x] in the high 32 bits, over zeros. *)

val signed : int64 -> int64
(** [signed x] is the low 32 bits of [x] as a signed integer. *)

val of_bool : bool -> int64
(** [of_bool b] is [1L] or [0L]. *)

(** {1:sources Sources}

    Each takes as many from a list. They raise [Failure] on another number. *)

val unary : ('x -> 'a) -> 'x list -> 'a
val binary : ('x -> 'x -> 'a) -> 'x list -> 'a
val ternary : ('x -> 'x -> 'x -> 'a) -> 'x list -> 'a
val quaternary : ('x -> 'x -> 'x -> 'x -> 'a) -> 'x list -> 'a

(** {1:floats Floats}

    Those of a type are computed on as doubles. *)

val of_bits : Dtype.t -> int64 -> float
(** [of_bits dt x] is the float of [dt] whose bits are the low ones of [x]. *)

val to_bits : Dtype.t -> float -> int64
(** [to_bits dt x] is the bits of [x] rounded to [dt]. A sum, a difference or a
    product of doubles that are floats of [dt] is so rounded once. *)

val to_odd : rest:float -> float -> float
(** [to_odd ~rest x] is [x + rest] rounded to odd, where [rest] is what [x] was
    rounded from less [x], or has its sign: {!to_bits} then rounds it to a
    narrower type as it would the exact sum. *)

val fma : Dtype.t -> float -> float -> float -> float
(** [fma dt x y z] is [x * y + z], which {!to_bits} rounds to [dt] as it would
    the exact number. *)

val least_normal : Dtype.t -> float
(** [least_normal dt] is the least normal number of [dt]. *)

val to_integer : nan:int64 -> is_signed:bool -> bits:int -> float -> int64
(** [to_integer ~nan ~is_signed ~bits x] is [x] rounded toward zero to an
    integer of [bits] bits, 32 or 64, the nearest there is if it is out of
    range, and [nan] if [x] is a NaN. *)

(** {1:cases Cases} *)

type 'line case = {
  name : string;
  lines : 'line list;  (** What computes it, from a thread's three words. *)
  want : int64 -> int64 -> int64 -> int64;  (** The result, from the same. *)
  agrees : want:int64 -> int64 -> bool;
}
(** The type for cases, whose instructions are ['line]s. *)

val agrees : ?error:float -> (int64 -> float) -> want:int64 -> int64 -> bool
(** [agrees ~error to_float ~want x] is [true] iff [x] is [want], both are NaNs
    of [to_float], or [x] is as near to [want] as [error], which is relative and
    [0.] by default. Any [x] is near a [want] whose magnitude is not between
    1e-30 and 1e30. *)

val test_cases :
  string ->
  'line case list ->
  threads:int ->
  (string -> string) ->
  Windtrap.test
(** [test_cases name cases ~threads run] tests, as [name], that each case gives
    each thread what it wants. [run words] runs [cases] on the three words of
    each thread, one thread's after another's, and is the results: a word for
    each thread, for each case in turn. *)
