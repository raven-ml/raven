(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Arithmetic on the last axis of tensors, for the library's other modules.

    A vector is on the last axis, and a number has the batch as its shape. *)

type ('b, 'd) x := (float, 'b, 'd) Nx.t

(** {1:places Places} *)

val part : int -> int -> ('b, 'd) x -> ('b, 'd) x
(** [part i j x] is the places from [i] to [j - 1] of [x]'s last axis. *)

val item : int -> ('b, 'd) x -> ('b, 'd) x
(** [item i x] is the place [i] of [x]'s last axis, without the axis. *)

(** {1:vectors Vectors} *)

val scale : ('b, 'd) x -> ('b, 'd) x -> ('b, 'd) x
(** [scale c v] is the vector [c v]. *)

val square : ('b, 'd) x -> ('b, 'd) x
(** [square v] is the number [v · v]. *)

val norm : ('b, 'd) x -> ('b, 'd) x
(** [norm v] is the length of [v], with a zero gradient where it is 0. *)

val unit : ('b, 'd) x -> ('b, 'd) x
(** [unit v] is [v] over its length, and NaN for the zero vector. *)

val solve :
  ('b, 'd) x * ('b, 'd) x ->
  ('b, 'd) x * ('b, 'd) x ->
  ('b, 'd) x * ('b, 'd) x ->
  ('b, 'd) x
(** [solve (a, x) (b, y) (c, z)] is the vector [v] with [a · v = x], [b · v = y]
    and [c · v = z]. It is not finite where [a], [b] and [c] lie in one plane.
*)

val halfway : ('b, 'd) x -> ('b, 'd) x * ('b, 'd) x
(** [halfway a] is the equation, for {!solve}, of the places as far from [a] as
    from the origin. *)

(** {1:branches Branches}

    A function whose formula fails somewhere computes it on other operands
    there, so that no derivative is infinite or NaN. *)

val root : ('b, 'd) x -> ('b, 'd) x
(** [root x] is the square root of [x], and 0 with a zero gradient where [x] is
    0 or negative. *)

val quotient : 'd Nx.bool_t -> ('b, 'd) x -> ('b, 'd) x -> ('b, 'd) x
(** [quotient ok a b] is [a / b] where [ok] holds, and 0 with a zero gradient
    elsewhere. *)

val least_sine : ('b, 'd) x -> float
(** [least_sine x] is the sine of the angle, at the dtype of [x], up to which
    two directions count as parallel. *)

val with_series :
  ('b, 'd) x -> float list -> (('b, 'd) x -> ('b, 'd) x) -> ('b, 'd) x
(** [with_series x terms closed] is a function of [x] that has a closed form
    away from zero, such as [sin h / h] as a function of [h²]. Where [x] is at
    least 0.05 it is [closed x]. Elsewhere it is the power series in [x] whose
    coefficients are [terms], the constant first. [closed] reads 0.05 in place
    of a smaller number, so it and its derivatives must be finite from there on.
*)
