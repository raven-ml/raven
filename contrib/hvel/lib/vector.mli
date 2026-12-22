(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Vectors: the implementation of {!Hvel.Vector}, and arithmetic on the last
    axis of tensors that the other modules share. *)

type ('b, 'd) x := (float, 'b, 'd) Nx.t

val move : ('b, 'd) x -> ('b, 'd) x -> ('b, 'd) x
val length : ('b, 'd) x -> ('b, 'd) x

(** {1:arithmetic Arithmetic}

    A vector [v] is on the last axis, and a number has the batch as its shape.
*)

val scale : ('b, 'd) x -> ('b, 'd) x -> ('b, 'd) x
(** [scale c v] is the vector [c v]. *)

val square : ('b, 'd) x -> ('b, 'd) x
(** [square v] is the number [v · v]. *)

val norm : ('b, 'd) x -> ('b, 'd) x
(** [norm v] is {!length}[ v], unchecked. *)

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
(** [least_sine x] is the sine of the angle, at the dtype of [x], below which
    two directions count as parallel. *)
