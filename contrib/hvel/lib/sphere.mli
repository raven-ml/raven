(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Spheres: the implementation of {!Hvel.Sphere}. *)

type ('b, 'd) x := (float, 'b, 'd) Nx.t

val make : center:('b, 'd) x -> radius:('b, 'd) x -> ('b, 'd) x
val through : ('b, 'd) x -> ('b, 'd) x -> ('b, 'd) x -> ('b, 'd) x -> ('b, 'd) x
val of_point : ('b, 'd) x -> ('b, 'd) x
val of_plane : ('b, 'd) x -> ('b, 'd) x

val of_surface :
  point:('b, 'd) x -> normal:('b, 'd) x -> curvature:('b, 'd) x -> ('b, 'd) x

val move : ('b, 'd) x -> ('b, 'd) x -> ('b, 'd) x
val scale : ('b, 'd) x -> ('b, 'd) x -> ('b, 'd) x
val normalize : ('b, 'd) x -> ('b, 'd) x
val center : ('b, 'd) x -> ('b, 'd) x
val radius : ('b, 'd) x -> ('b, 'd) x
val curvature : ('b, 'd) x -> ('b, 'd) x
val normal_at : ('b, 'd) x -> ('b, 'd) x -> ('b, 'd) x
val signed_distance : ('b, 'd) x -> ('b, 'd) x -> ('b, 'd) x
val closest : ('b, 'd) x -> ('b, 'd) x -> ('b, 'd) x
val inner_product : ('b, 'd) x -> ('b, 'd) x -> ('b, 'd) x
val meet : ('b, 'd) x -> ('b, 'd) x -> (circle:('b, 'd) x * hit:'d Nx.bool_t)

val square_radius : ('b, 'd) Algebra.t -> ('b, 'd) x
(** [square_radius s] is the squared radius of the element [s], negative for one
    that no point satisfies. *)
