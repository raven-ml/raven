(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Regions of an array, as a [Slice] by ranges selects them, whether two share
    an element, and the region of its operand a movement places at one. *)

type axis = { first : int; count : int; step : int; back : bool }
(** The type for a region along an axis, ascending: its first index, its
    count, its step, [1] where it holds one element, and whether the region
    runs backwards. *)

val axis : Nx_array.Move.range -> axis
(** [axis r] is the range [r] ascending. *)

val axes : Nx_array.Move.range iarray -> axis array
(** [axes rs] is {!axis} of each range of [rs]. *)

val extent : axis -> int
(** [extent a] is the number of indices from [a]'s first to its last. *)

val gcd : int -> int -> int
(** [gcd a b] is the greatest common divisor of [a] and [b], [|a|] where [b]
    is [0]. *)

val meet : axis array -> axis array -> bool
(** [meet b c] is [true] iff the regions [b] and [c] share an element. *)

val common : axis array -> axis array -> axis array option
(** [common b c] is the region of the elements [b] and [c] share, ascending, or
    [None] where they share none. *)

(** {1:sources Sources} *)

val once : Nx_array.Move.window -> int -> bool
(** [once w n] is [true] iff [n] windows [w] read each element of their axis at
    most once: no two taps read one element. *)

type source = {
  region : Nx_array.Move.range iarray;
  flipped : int list;
  summed : int list;
  order : int list;
}
(** The type for the elements of a movement's operand that it places at a region
    of its result: the operand's [region], each step positive; the axes of the
    result's region that run backwards along [region], ascending; those along
    which a broadcast repeats each element, ascending; and its other axes of
    more than one element, in the order [region] runs them, outermost first. *)

val source :
  Nx_array.Move.t -> int array -> Nx_array.Move.range iarray -> source option
(** [source mv s r] is the region of the operand of shape [s] whose elements
    [mv] places at the region [r] of its result: a piece at [r], flipped along
    [flipped], its axes ordered by [order] after the others and [summed] summed,
    lies at [region] in C order. An axis of [r] may run along several axes of
    the operand, and several of its axes along one: [r] at [0:8:2] of
    [reshape [16]] of a [4; 4] array is the region [[0:2; 0:4:2]], and [r] at
    [[0; :; :]] of [reshape [2; 3; 4]] of a [4; 6] array is [[0:2; 0:6]]. [None]
    where those elements are not the elements of one region of the operand, each
    once, as where two windows share elements. [r] holds an element. *)
