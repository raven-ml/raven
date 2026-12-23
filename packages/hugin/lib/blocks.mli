(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** The guides a figure shows, and what each stands beside.

    {!build} reads a resolved figure into a tree: a panel per data area, a grid
    per written grid and per arrangement of facet panels. It adds the axes,
    headers and legends that are not written, drops the labels that a neighbour
    shows, titles once the axes that neighbours share, and puts each guide on
    the smallest node holding the panels it serves. No length is known yet. *)

(** The type for nodes holding guides of type ['g]: their specifications, or the
    guides laid out from them. *)
type 'g node =
  | Panel of {
      id : Common.id;
      coord : Coord.t;
      ratio : float option;
          (** The height of the image of its y domain over that of its x domain.
          *)
      rooms : Rooms.ends * Rooms.ends;  (** Of the scales its axes show. *)
      least : float * float;  (** Its least width and height, for its rooms. *)
      guides : 'g list;
    }
  | Grid of 'g grid

and 'g grid = {
  id : Common.id;
  widths : float array;  (** The weights of its tracks. *)
  heights : float array;
  gap : float;  (** In em. *)
  facets : bool;  (** Its cells are the panels of one cell's facets. *)
  cells : 'g cell list;
  guides : (int list * 'g) list;
      (** Each with the block of cells it stands beside, by their place. *)
}

and 'g cell = { r0 : int; c0 : int; nr : int; nc : int; node : 'g node }
(** The type for cells: the first row and column, how many of each, and what
    lies there. *)

val build :
  Resolved.t ->
  Rooms.asks ->
  Resolved.fitted array ->
  own:int list ->
  cells:(Common.id * Arrange.content) list ->
  Common.id ->
  Arrange.shaped ->
  Guide.spec node
(** [build r asks scales ~own ~cells id s] is the node of the figure [s] of [r],
    of root [id] and cells [cells], which reads the scales [own] of [scales], in
    a grid of one cell, which gives a panel at the root the data area of
    [Size.panels].

    A written legend is on the smallest node holding the cells it is written in,
    and a scale with none has one on the smallest node holding the panels its
    keyed readers lie in, hidden if none is keyed: its ticks are still those of
    a guide there. A categorical legend whose readers each have the data of a
    position channel of their mark, whose axis is shown in their panels, is left
    out: the axis names its categories. A written one is kept. An inset's title
    is set as a cell's. *)

val is_page : Common.id -> bool
(** [is_page id] is [true] iff the figure of root [id] is no inset. *)

val fractions : Figure.inside -> float * float
(** [fractions c] is where the place [c] lies across and down a box, from [0.]
    at its left or top edge to [1.] at its right or bottom edge. *)
