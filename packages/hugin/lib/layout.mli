(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Laid-out figures: panels and guides placed on the page. *)

module Box2 := Hugin_gg.Box2
module Ticks := Hugin_kit.Ticks

type panel = {
  id : Common.id;
  box : Box2.t;
  domain : Box2.t;  (** [box] less the rooms of the scales its axes show. *)
  projection : Coord.projection;
}

type sheet = {
  root : Common.id;  (** The figure's root. *)
  on : Box2.t;
  panels : (panel * Coord.t) list;
  scales : int list;
      (** The indices in the resolved figure of those its marks read. *)
  frozen : Ticks.t array;  (** Per scale of the resolved figure. *)
  guides : Guide.t list;  (** On the page, in drawing order. *)
}
(** A figure laid out on its box of the page: the whole of it, or an inset's. *)

type t

val layout : ?prev:t -> ?theme:Theme.t -> Size.t -> Resolved.t -> t
val size : t -> float * float
val panels : t -> panel list
val warnings : t -> Common.warning list

(** {1:parts Parts} *)

val resolved : t -> Resolved.t
val theme : t -> Theme.t

val texts : t -> Texts.t
(** [texts l] is the texts that laying [l] out has set. *)

val sheets : t -> sheet list
(** [sheets l] is the figure, then its insets, in the order they are painted. *)

val rooms : t -> int -> Role.axis -> float -> float * float
(** [rooms l i axis length] is the rooms, in points, that the side along [axis]
    of the scale [i] keeps at its low and high ends, on a side [length] long. *)

val guides : t -> Guide.t list
(** [guides l] is the guides of each of the {!sheets} of [l]. *)

val equal : t -> t -> bool
val pp : Format.formatter -> t -> unit
