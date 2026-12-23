(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Guides: axes, facet headers, legends and titles, each laid out along one
    side of a node of the layout, in the frame of that side.

    The frame of a side has y down, as the layout works from the page's top
    ({!flip} puts a guide on the page, whose y is up), and its origin at the
    side's start: the top-left corner of the node's data hull for [`Left] and
    [`Top], the top-right for [`Right], and the bottom-left for [`Bottom]. A
    guide's depth is how far it reaches beyond its side; its reach past an end
    of the side is a protrusion on the adjacent side. *)

module P2 := Hugin_gg.P2
module Box2 := Hugin_gg.Box2
module Text := Hugin_text.Text
module Ticks := Hugin_kit.Ticks

val gap_em : float
(** [gap_em] is the gap, in em, between a legend and what it stands beside. *)

val pad_em : float
(** [pad_em] is the pad, in em, between ticks, panels and swatches and their
    texts, and between an inside legend and the edges of its corner. *)

val clear_em : float
(** [clear_em] is the least distance, in em, between two labels. *)

val rule_em : float
(** [rule_em] is the width, in em, of axis lines and ticks. *)

val inside_bar_em : float
(** [inside_bar_em] is the length, in em, of the colour bar of an inside legend.
*)

type sides = { left : float; right : float; top : float; bottom : float }
(** Lengths beyond each side of a box, in points. *)

val no_sides : sides
(** [no_sides] is zero on every side. *)

val on : sides -> Figure.side -> float
(** [on p s] is the length of [p] beyond the side [s]. *)

val horizontal : Figure.side -> bool
(** [horizontal s] is [true] iff [s] is [`Top] or [`Bottom]. *)

val longest : ('a -> float) -> 'a list -> float
(** [longest f l] is the greatest of [0.] and the [f x] for the [x] of [l]. *)

(** {1:elements Elements} *)

type placed = {
  text : Text.t;
  set : Text.Layout.t;
  at : P2.t;
  data : bool;
  turned : bool;
}
(** A text set with its anchor at [at], turned a quarter turn about it, to read
    from bottom to top, if [turned]. [data] tells category labels, drawn
    whatever glyphs they lack, from figure text, which must have every glyph. *)

val text_box : placed -> Box2.t
(** [text_box p] is the box of [p] where [p.at] is a point of a plane with y up.
    Its width and height are the same in any frame. *)

type element =
  | Text of placed  (** A title or header, in ink. *)
  | Label of placed  (** A tick or legend label. *)
  | Line of P2.t * P2.t  (** The axis line of a side. *)
  | Rules of (P2.t * P2.t) list  (** Ticks. *)
  | Grid_lines of (P2.t * P2.t) list  (** Drawn under the marks. *)
  | Bar of { box : Box2.t; scale : int; vertical : bool }
      (** A colour bar of the scale [scale], which runs up if [vertical]. *)
  | Swatch of {
      box : Box2.t;
      scale : int;
      entry : int;
      entries : int;
      u : float;  (** The entry's normalised value. *)
    }

(** {1:specs Guide specifications} *)

type axis_part =
  | Ticks of { labelled : bool }
      (** The axis proper; unlabelled where the next panel on its side labels
          it. *)
  | Header of { cat : int; title : Text.t list option }
      (** A facet header, its category's index, read after the scale's title if
          [title] has the titles its explicit axes set. *)
  | Scale_title of { headers : bool; titles : Text.t list }
      (** The title of axes or of headers, with the titles their explicit axes
          set. *)

type kind =
  | Axis of { guide : Figure.guide; scale : int; part : axis_part }
      (** A part of the axis of the position or facet scale [scale], its index
          in the resolved figure's scales. *)
  | Legend of { guide : Figure.guide; scale : int }
  | Title of { align : Text.Layout.halign; text : Text.t; whole : bool }
      (** A figure title, of the [whole] figure or of some of its cells. *)
  | Frame  (** The axis line of a side of a panel that shows no axis. *)

val check_mapped : Common.id -> Text.t -> Text.Layout.t -> unit
(** [check_mapped id t l] raises [Invalid_argument], as [layout] of the guide
    [id], if a character of the figure text [t], set as [l], is in no face. *)

val tier : kind -> int
(** [tier k] is the tier of a guide of kind [k], from [0] outward: axes and
    frames, the titles of axes, headers, the titles of headers, legends, figure
    titles. *)

val legend_tier : int
(** [legend_tier] is the tier of legends. *)

val title_tier : int
(** [title_tier] is the tier of figure titles, the outermost. *)

val tiers : int
(** [tiers] is the number of tiers. *)

type spec = { id : Common.id; side : Figure.side; kind : kind }

val inside : spec -> Figure.inside option
(** [inside g] is the place of [g] if it is an inside legend, laid out as a
    legend on the right and then moved to that place in the data area of the
    panel it is on. *)

(** {1:laid Laid-out guides} *)

type t = {
  spec : spec;
  length : float;  (** Of the side it was laid along. *)
  bounds : Box2.t option;  (** Of every element it may draw, in its frame. *)
  reach : float;  (** The length of its side that its texts or rows take. *)
  least : float;
      (** The length its side needs: [reach], or if its texts break, what their
          longest words take. *)
  wrap : float;  (** The length its texts or rows broke at. *)
  elements : element list;
}

type cx
(** Measurements and the scales and ticks guides show. *)

val cx : Texts.t -> Resolved.fitted array -> cx
(** [cx texts scales] measures text as [texts] sets it. *)

val with_ticks : Ticks.t array -> cx -> cx
(** [with_ticks ts cx] is [cx] with the ticks of each scale. *)

val choose : cx -> (spec * float) list -> Ticks.t array
(** [choose cx gs] is the ticks of each scale: its explicit ticks if it sets
    some, and otherwise chosen once against every guide of [gs] showing it, at
    its length, so that labels overlap on none: every category for a facet
    scale, a categorical legend and an axis of names, whose side then needs
    their room as its [least]. Labels are in the scale's notation. *)

val lay :
  cx ->
  spec ->
  length:float ->
  rooms:float * float ->
  side:(float -> float) ->
  across:float ->
  wrap:float ->
  t
(** [lay cx g ~length ~rooms ~side ~across ~wrap] is [g] laid out along a side
    [length] long of a data hull [across] deep, with the ticks of [cx]. An
    axis's ticks lie along the side less [rooms], the lengths kept at its low
    and high ends, and [side d] is the least length of a side whose ticks lie
    along [d] points. A horizontal legend sets as many entries per row as fit in
    [wrap]. Titles, the title of a colour bar, headers above and below, and the
    names of a horizontal axis break at their spaces: each name at its share of
    an image of the domain [wrap] long, or at what a longer word beside it
    leaves, the others at [wrap]. A hidden guide draws nothing. *)

val has_title : Resolved.fitted -> Text.t list -> bool
(** [has_title s titles] is [true] iff the axes of [s] have a written title: one
    of [titles], which explicit axes set, or if it is empty, one of the channels
    that read [s]. A note of their ticks is none. *)

val clip : t -> t
(** [clip g] is [g] with {!field-bounds} that end where its side does. *)

val breaks : cx -> spec -> bool
(** [breaks cx g] is [false] iff [g] is a legend of entries, whose rows wrap in
    place of its texts. *)

val protrusion : t -> sides
(** [protrusion g] is the depth of [g] on its side and its reach past the ends
    on the adjacent sides, from its bounds. *)

val is_bar : t -> bool
(** [is_bar g] is whether [g] draws a colour bar. *)

val move : P2.t -> t -> t
(** [move p g] is [g] with its frame's origin at [p]. *)

val slide : float -> t -> t
(** [slide a g] is [g] moved [a] along its side. *)

val flip_box : float -> Box2.t -> Box2.t
(** [flip_box h b] is the box [b] of a page of height [h] with y down, on that
    page with y up. *)

val flip : float -> t -> t
(** [flip h g] is [g], laid out from the top of a page of height [h] with y
    down, on that page with y up. *)

val equal : t -> t -> bool
val pp : Format.formatter -> t -> unit

val pp_box : Format.formatter -> Box2.t -> unit
(** [pp_box ppf b] formats [b] by its corners. *)
