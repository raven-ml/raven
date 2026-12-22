(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** The rows of a mark in one panel, as its draw function sees them. *)

module P2 := Hugin_gg.P2
module Path := Hugin_gg.Path
module Color := Hugin_gg.Color
module Text := Hugin_text.Text
module Picture := Hugin_vg.Picture
module Scale := Hugin_kit.Scale

(** {1:columns Columns} *)

(** The values of one binding, one per row. *)
type col =
  | Col : {
      role : ('d, 'r) Role.t;
      values : 'r array;  (** In the range, missing values as {!Mark.get}. *)
      norm : float array option;  (** Normalised, if it reads a scale. *)
      unclamped : float array option;
          (** The values of [norm] without clamping, if its scale clamps. *)
      fn : (float -> 'r) option;  (** The range, if it reads a scale. *)
      ticks : float array option;  (** The frozen ticks of its scale. *)
      levels : float array option;  (** The levels of its scale, if it steps. *)
      normalize : (float -> float) option;  (** On quantities. *)
      cats : int array option;
          (** On a band scale, each row's index in its domain, [-1] where
              missing. *)
      band : float option;  (** On a band scale, its bandwidth. *)
      zero : float option;
          (** On a continuous scale, the normalised value of [0.] clamped into
              its domain. *)
      start : float array option;
          (** For a stacked length, the normalised start of each row's
              interval; [values] holds its end. *)
    }
      -> col

(** {1:rows Rows} *)

(** A fitted scale of any kind. *)
type fitted = Fitted : 'd Scale.t -> fitted

type t = {
  id : Common.id;
  shape : int array;
  index : int array;
  texts : Texts.t;  (** Those of the figure's theme. *)
  projection : Coord.projection;
  axes : fitted option * fitted option;
      (** The fitted scales that the panel's channels on x and y read. *)
  domain : Hugin_gg.Box2.t;
      (** The normalised positions onto which the panel maps the domains of
          [axes]: the unit square less their rooms. *)
  cut : Hugin_gg.Box2.t;
      (** Where {!points} and {!project} cut: along an axis the mark positions
          on a scale, the image of that scale's domain, and the unit square
          along another. *)
  cols : col list;
  dropped : bool array;  (** Which rows are dropped, none of {!present} ones. *)
  whole : t option;
      (** The rows of which {!present} left some out, for {!series}. *)
  edges : int option * int option;
      (** The axes, counted from the first, along which the positions on x and
          on y are given by edges, as [Mark.edges] gives them. *)
  warn : string -> unit;
}

val select : t -> int array -> t
(** [select r ks] is the rows [ks] of [r], in that order, alone: {!series} sees
    no other. *)

val present : t -> t
(** [present r] is the rows of [r] that are not dropped: those a mark sees. The
    functions below but {!normalized} and {!get} take such rows. *)

val alike : t -> t -> bool
(** [alike r r'] is [true] iff [r] and [r'] bind the same roles, in one order,
    to the same values. *)

val unplaced : t -> bool
(** [unplaced r] is [true] iff the x or the y of a row of [r] is missing. *)

(** {1:observing Observing} *)

val length : t -> int
val get : t -> ('d, 'r) Role.t -> 'r array option
val normalized : t -> ('d, 'r) Role.t -> float array option
val range : t -> ('d, 'r) Role.t -> (float -> 'r) option
val ticks : t -> ('d, 'r) Role.t -> float array option
val levels : t -> ('d, 'r) Role.t -> float array option

val unclamped : t -> ('d, 'r) Role.t -> float array option
(** [unclamped r role] is {!normalized}, but for a scale that clamps, the values
    without clamping. The array is shared. *)

val normalize : t -> (float, 'r) Role.t -> (float -> float) option
val scale : t -> [ `X | `Y ] -> 'd Scale.kind -> 'd Scale.t option
val edges : t -> [ `X | `Y ] -> int option

val tiles : t -> [ `X | `Y ] -> bool
(** [tiles r axis] is [false] iff the position on [axis] is given by edges and
    two of its cells run in opposite directions once normalised. *)

val positions : t -> float array * float array
val points : t -> float array * float array
val extent : t -> [ `X | `Y ] -> float array * float array
val project : t -> Path.t -> Path.t
val series : t -> t list list

val glyphs : Color.t -> P2.t -> Text.Layout.t -> Picture.t
(** [glyphs c at l] is the glyph runs of [l] with its anchor at [at], in [c]
    where its text sets no colour. *)

val text :
  ?halign:Text.Layout.halign ->
  ?valign:Text.Layout.valign ->
  t ->
  Color.t ->
  P2.t ->
  Text.t ->
  Picture.t
