(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** The lengths of rows and columns, and where each guide stands.

    Given a tree of panels and grids whose guides have their depths, {!solve} is
    the box of each node and the size of the page, and {!placed} where each
    guide goes. The data areas of a column share their edges and those of a row
    their tops and bottoms. The guides on one edge stack outward in steps that
    line up along it. Only data areas take tracks: a grid's gaps hold the guides
    that meet there. No scale and no tick is read.

    Boxes are in points from the top left of the page, [y] down. [em] is the
    theme's text size. *)

module P2 := Hugin_gg.P2
module Box2 := Hugin_gg.Box2

type laid = { guide : Guide.t; band : int; start : float }
(** The type for laid-out guides, in the band of their side and tier counted
    outward, [start] along their side. *)

type geo = {
  hull : Box2.t;  (** Of the node's data areas. *)
  cell : Box2.t;
      (** Of the cells it lies in, past the hull of a panel of a fixed aspect.
      *)
  kids : geo list;  (** Of the cells of a grid. *)
}
(** The type for the boxes of a node. *)

(** {1:solving Solving} *)

exception Needs of (float * float) * Guide.t list
(** The size a figure needs, no side of it shorter than the page's, and its
    guides. *)

val up : float -> float
(** [up x] is [x] rounded up to the hundredth of a point that sizes are named
    in, as the lengths of {!Needs} that are not the page's are. *)

val solve :
  float ->
  float * float ->
  Size.t ->
  final:bool ->
  laid Blocks.node ->
  geo * (float * float)
(** [solve em unit size ~final root] is the boxes of [root] at [size] and the
    page's size, [unit] being the least width and height of the data area of a
    track of weight [1.]. Along a side of the page too short for [root], the
    data areas have their least lengths and the page keeps its own, so the boxes
    pass its end.

    Raises {!Needs} with a larger size if [final] and a side of the page is too
    short for [root], and [Invalid_argument] if [root] needs lengths beyond the
    range of floats. *)

val part : float -> laid Blocks.node -> laid Blocks.node
(** [part em node] is [node] with the legends of each side following one another
    along it, a gap apart, in the first band that holds them, those inside one
    place of a panel in one column, and the titles of a figure sharing a band
    where they lie apart. Decided at the shortest lengths a figure can take,
    what fits a side still fits it when it grows. *)

(** {1:placing Placing} *)

val placed : float -> laid Blocks.node -> geo -> (Guide.t * P2.t) list
(** [placed em node geo] is each laid guide of [node] with the origin of its
    frame on the page, those of its cells first. *)

val frame : geo -> Guide.spec -> Box2.t
(** [frame geo g] is the box [g] stands beside: the hull across its side, and
    along it the hull for an axis, a header, a frame or a legend, or the cell
    for the title of an axis, a header or a figure. *)

val slide : float -> Guide.t -> Guide.t
(** [slide a g] is [g] moved [a] along its side. *)

(** {1:walking Walking} *)

val fold :
  ('a -> 'g Blocks.node -> geo -> 'a) -> 'a -> 'g Blocks.node -> geo -> 'a
(** [fold f acc node geo] folds [f] over the nodes of [node] with their boxes in
    [geo], the cells of a grid before it. *)

val beside : 'g Blocks.node -> geo -> (geo * 'g) list
(** [beside node geo] is each guide of [node], those of its cells aside, with
    the boxes of the cells it stands beside. *)

val map : (geo -> 'g -> 'h) -> 'g Blocks.node -> geo -> 'h Blocks.node
(** [map f node geo] is [node] with each guide [x] of its nodes replaced by
    [f geo x], [geo] being the boxes of the cells it stands beside. *)
