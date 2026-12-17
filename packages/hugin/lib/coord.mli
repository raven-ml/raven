(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Coordinate systems. *)

module P2 := Hugin_gg.P2
module Box2 := Hugin_gg.Box2
module Affine := Hugin_gg.Affine

type t = Cartesian of { aspect : float option; axes : bool }

val cartesian : ?aspect:float -> ?axes:bool -> unit -> t

val axes : t -> bool
(** [axes c] is whether [c] draws the axes that no figure writes. *)

val equal : t -> t -> bool
val pp : Format.formatter -> t -> unit

(** {1:projections Projections} *)

type projection

val project : t -> Box2.t -> projection
(** [project c box] is the projection of [c] onto [box]. *)

val point : projection -> float -> float -> P2.t
val invert : projection -> P2.t -> (float * float) option

val affine : projection -> Affine.t
(** [affine p] is the affine map that [p] is. *)
