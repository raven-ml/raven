(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** The interface marks are made with. *)

module P2 := Hugin_gg.P2
module Path := Hugin_gg.Path
module Color := Hugin_gg.Color
module Text := Hugin_text.Text
module Picture := Hugin_vg.Picture
module Scale := Hugin_kit.Scale

(** {1:channels Channels} *)

val kind : ('d, 'r) Channel.t -> 'd Scale.kind option
val edges_axis : ('d, 'r) Channel.t -> int option
val varies : int array -> ('d, 'r) Channel.t -> int -> bool

(** {1:bindings Bindings} *)

type binding = Figure.binding

val bind :
  ?imply:'d Scale.t ->
  ?stack:Hugin_kit.Stack.offset ->
  ('d, 'r) Role.t ->
  ('d, 'r) Channel.t ->
  binding

(** {1:rows Rows} *)

type rows = Figure.rows

val id : rows -> Common.id
val length : rows -> int
val shape : rows -> int array
val index : rows -> int array
val get : rows -> ('d, 'r) Role.t -> 'r array option
val normalized : rows -> ('d, 'r) Role.t -> float array option
val range : rows -> ('d, 'r) Role.t -> (float -> 'r) option
val ticks : rows -> ('d, 'r) Role.t -> float array option
val levels : rows -> ('d, 'r) Role.t -> float array option
val normalize : rows -> (float, 'r) Role.t -> (float -> float) option
val scale : rows -> [ `X | `Y ] -> 'd Scale.kind -> 'd Scale.t option
val positions : rows -> float array * float array
val points : rows -> float array * float array
val extent : rows -> [ `X | `Y ] -> float array * float array
val edges : rows -> [ `X | `Y ] -> int option
val projection : rows -> Coord.projection
val panel_domain : rows -> Hugin_gg.Box2.t
val project : rows -> Path.t -> Path.t
val series : rows -> rows list list
val theme : rows -> Theme.t

val text :
  ?halign:Text.Layout.halign ->
  ?valign:Text.Layout.valign ->
  rows ->
  Color.t ->
  P2.t ->
  Text.t ->
  Picture.t

val warn : rows -> string -> unit

(** {1:reducers Reducers} *)

type reducer = Figure.reducer

val m4 : reducer
val cells : reducer
val raster : reducer

(** {1:making Making marks} *)

type reach = Figure.reach

val past : (rows -> float) -> reach
val drawn : reach
val broadcast : ?shape:int array -> binding list -> int array

val v :
  name:string ->
  ?reduce:reducer ->
  ?coord:Coord.t ->
  ?shape:int array ->
  ?swatch:(rows -> Picture.t) ->
  ?reach:reach ->
  binding list ->
  (rows -> Picture.t) ->
  Figure.t
