(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** The rooms that a panel's sides keep for the ink of its marks.

    A side maps the domain of a scale onto its length less a room at each end,
    so that ink reaching past its positions stays in the panel. {!gather} reads
    from a figure what its marks ask of each end; the rooms, and the length of
    the domain's {e image} between them, are then functions of the side's length
    alone. Lengths are in points. *)

module Text := Hugin_text.Text

type ask = {
  at : float;
      (** How far the ink's position lies from the end, as a share of the image.
      *)
  ink : float;  (** How far the ink reaches past its position. *)
  by : Common.id;  (** The mark that draws it. *)
  text : Text.t option;  (** The text that draws the ink, if one does. *)
}
(** The type for what a mark asks of an end: a room of at least [ink -. at *. d]
    on a side whose image is [d] long. *)

type ends = { low : ask list; high : ask list }
(** The type for the asks of the two ends of a side. *)

type asks = (ends * ends) array
(** The type for the ends of the sides along x and y of each scale of a figure.
*)

val gather : ?without:Common.id -> Texts.t -> Resolved.t -> asks
(** [gather ~without texts r] is the asks on the sides of each scale of [r],
    less those of the mark [without]. A mark with a reach asks on each scale its
    positions read: for its reach past the hull of its positions, or for what
    each row draws past its own. The ink also clears half the line drawn on the
    panel's edge. *)

val asks_on : asks -> int -> Role.axis -> ends
(** [asks_on asks i axis] is the ends of the sides along [axis] of the scale
    [i]. *)

val no_asks : ends
(** [no_asks] is the ends of a side that keeps no room. *)

(** {1:lengths Lengths} *)

val room : ends -> float -> float * float
(** [room e l] is the least rooms at the low and high ends of a side [l] long
    that meet [e]. A side too short for them keeps those of the shortest that
    holds them. *)

val rounding : float -> float
(** [rounding x] is how far rounding may take a length from its value, where its
    ends lie as far as [x] on the page. *)

val image : ?place:float -> ends -> float -> float
(** [image ~place e l] is the length onto which a side [l] long, its far end at
    [place], maps its domain: [0.] if it is within the {!rounding} of [l] or of
    [place], as at the least length of a domain whose ends both reach an edge.
    [place] defaults to [0.]. *)

val side_of : ends -> float -> float
(** [side_of e d] is the least length of a side whose image is at least [d]
    long. It never decreases with [d]. *)

val least_side : ends -> float
(** [least_side e] is the least length of a side that holds the rooms of [e]. *)

val binding : ends -> ask list
(** [binding e] is the asks of [e] that set the {!least_side}, where its image
    is the longest that a side so short holds. *)
