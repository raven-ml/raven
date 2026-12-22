(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** The lanes of a value: its elements in the flat order of its shape, the last
    axis varying fastest. *)

val sizes : Ops.sint list -> int list
(** [sizes s] is the sizes of the shape [s].

    Raises [Invalid_argument] if one is symbolic. *)

val positions : int list -> int list list
(** [positions sizes] is the position of each lane of a value of sizes [sizes],
    in order. A scalar has one lane, at [[]]. *)

val at : Ops.t -> int list -> Ops.t
(** [at x p] is [x] indexed at the constants [p], which may be fewer than its
    axes. *)

val uniform : Ops.t -> Ops.t option
(** [uniform x] is the scalar that every lane of [x] is, if [x] expands a scalar
    or stacks one. *)

val lane_of : Ops.t -> (Ops.t * int) option
(** [lane_of u] is the vector and the place that the scalar [u] holds the bits
    of a lane of, if it is one at a constant place. *)

val permuted : 'a list -> int list -> int list -> 'a list
(** [permuted lanes sizes order] is the lanes of the permutation by [order] of a
    value of sizes [sizes] whose lanes are [lanes]. *)

val is_shape_changing_bitcast : Ops.t -> bool
(** [is_shape_changing_bitcast u] is [true] iff [u] is a bitcast to another
    shape: no lane of it is a lane of its source. *)
