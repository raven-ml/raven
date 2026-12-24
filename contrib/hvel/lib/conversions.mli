(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** The conversions of {!Hvel.Algebra}. *)

type ('b, 'd) x := (float, 'b, 'd) Nx.t

val vector_basis : Algebra.basis
val line_basis : Algebra.basis
val plane_basis : Algebra.basis
val sphere_basis : Algebra.basis
val circle_basis : Algebra.basis
val motion_basis : Algebra.basis
val of_motion : ('b, 'd) x -> ('b, 'd) Algebra.t
val to_motion : ('b, 'd) Algebra.t -> ('b, 'd) x
val of_point : ('b, 'd) x -> ('b, 'd) Algebra.t
val to_point : ('b, 'd) Algebra.t -> ('b, 'd) x
val of_line : ('b, 'd) x -> ('b, 'd) Algebra.t
val to_line : ('b, 'd) Algebra.t -> ('b, 'd) x
val of_plane : ('b, 'd) x -> ('b, 'd) Algebra.t
val to_plane : ('b, 'd) Algebra.t -> ('b, 'd) x
val of_sphere : ('b, 'd) x -> ('b, 'd) Algebra.t
val to_sphere : ('b, 'd) Algebra.t -> ('b, 'd) x
val of_circle : ('b, 'd) x -> ('b, 'd) Algebra.t
val to_circle : ('b, 'd) Algebra.t -> ('b, 'd) x

val across : ('b, 'd) x -> ('b, 'd) x -> ('b, 'd) Algebra.t
(** [across n p] is the plane through the point [p] whose normal is [n], of
    length 1. *)

val carrier : ('b, 'd) Algebra.t -> ('b, 'd) Algebra.t
(** [carrier c] is the plane that holds the circle [c]. Its normal has length 1
    where [c] has the scale its type states. *)
