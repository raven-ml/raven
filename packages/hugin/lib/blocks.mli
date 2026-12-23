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

type 'g node = {
  id : Common.id;
  guides : (int list * 'g) list;
      (** Each with the cells it stands beside, by their place in the grid, or
          none if it stands beside the whole node. *)
  body : 'g body;
}
(** The type for nodes holding guides of type ['g]: their specifications, or the
    guides laid out from them. *)

and 'g body = Panel of panel | Grid of 'g grid

and panel = {
  coord : Coord.t;
  ratio : float option;
      (** The height of the image of its y domain over that of its x domain. *)
  rooms : Rooms.ends * Rooms.ends;  (** Of the scales its positions read. *)
  marked : bool;  (** Whether a mark lies in it. *)
}

and 'g grid = {
  widths : float array;  (** The weights of its tracks. *)
  heights : float array;
  gap : float;  (** In em. *)
  facets : bool;  (** Its cells are the panels of one cell's facets. *)
  cells : 'g cell list;
}

and 'g cell = { r0 : int; c0 : int; nr : int; nc : int; node : 'g node }
(** The type for cells: the first row and column, how many of each, and what
    lies there. *)

val cells : 'g node -> 'g cell list
(** [cells node] is the cells of a grid, and none of a panel. *)

val with_guides : ('g node -> (int list * 'h) list) -> 'g node -> 'h node
(** [with_guides f node] is [node] with the guides [f n] on each node [n] of it.
*)

val build :
  Resolved.t -> Rooms.asks -> Common.id -> Arrange.shaped -> Guide.spec node
(** [build r asks id s] is the node of [s], the figure of root [id] of [r],
    whose panels have the rooms of [asks]. It is in a grid of one cell, which
    gives a panel at the root the data area of [Size.panels].

    A written legend is on the smallest node holding the cells it is written in,
    and a scale with none has one on the smallest node holding the panels its
    keyed readers lie in, hidden if none is keyed: its ticks are still those of
    a guide there. A categorical legend whose readers each have the data of a
    position channel of their mark, whose axis is shown in their panels, is left
    out: the axis names its categories. A written one is kept. An inset's title
    is set as a cell's. *)
