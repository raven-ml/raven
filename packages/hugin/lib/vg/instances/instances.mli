(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** The rules of stamps that every renderer follows: which instances show and
    which colours they paint with, and the walks of a stamp's picture that
    decide them.

    An instance of a stamp paints the stamp's picture scaled and moved to its
    position, with the picture's pens: whatever its scale, its strokes reach as
    far beyond their paths as the picture's do. *)

open Hugin_gg
open Hugin_vg

val everywhere : Box2.t
(** [everywhere] is the box from [-1e15] to [1e15] along both axes. *)

val far : Box2.t
(** [far] is the box from [-2{^1000}] to [2{^1000}] along both axes, beyond any
    page or frame a renderer writes. A renderer cuts each leaf, in its own
    coordinates, to the points its map takes into [far], grown by the reach of
    its pen, before mapping it ({!Hugin_gg.Path.crop}, {!Hugin_gg.Path.cut}), so
    that every point it maps is a float with room to spare: a point the map
    takes beyond the floats is cut from a segment along its own line, about
    [2{^1000}] beyond the page. An open subpath that leaves [far] and comes back
    starts its dash pattern afresh there, and a closed one carries it across a
    run along the edge of [far]: so far from the page that the precision
    renderers promise leaves the phase free past it in the raster, and the
    vector renderers state it. *)

val mapped : Affine.t -> (unit -> Box2.t option) -> Box2.t option
(** [mapped m box] is the box [box ()] mapped through [m], or [None] if [box ()]
    is [None]. It is {!everywhere} if either box lies beyond the range of
    floats, for which [box] raises [Invalid_argument]: what reaches that far is
    taken to show everywhere. *)

val extent : scaled:bool -> pen:float -> Affine.t -> Picture.t -> Box2.t option
(** [extent ~scaled ~pen m p] is a box holding what [p] paints under [m], as
    {!mapped}, or [None] if it paints nothing. Its strokes have the pens of [p]:
    a caller grows the box by the {!reach} of those it paints with, [pen] times
    as wide.

    The clips of [p] cut the box only if [p] is painted neither [scaled], as by
    a stamp that scales its instances, nor with wider pens: a stroke that misses
    a clip may meet it at another scale, or with a wider pen. *)

val meets : Box2.t -> Box2.t -> Box2.t option
(** [meets a b] is the box of the points in both [a] and [b], or [None] if they
    have none or only touch, to within rounding, each extending past the other
    along an axis: what a leaf whose box touches a clip's box paints is nothing,
    however rounding has placed the two. A box within the other meets it,
    however thin. *)

val exists : (Picture.t -> bool) -> Picture.t -> bool
(** [exists f p] is [true] iff [f] holds of [p] or of a picture within it. *)

val fold_strokes :
  (Affine.t -> Stroke.t -> 'a -> 'a) -> Affine.t -> Picture.t -> 'a -> 'a
(** [fold_strokes f m p acc] folds [f] over the strokes of [p], in order, each
    with [m] composed with the transforms above it within [p]. It skips the
    strokes under a composition that {!Hugin_gg.Affine.invert} gives no
    inverse, which paint nothing. *)

val reach : Affine.t -> float -> Picture.t -> float
(** [reach m k p] is how far the strokes of [p] under [m] reach beyond their
    paths, their lengths multiplied by [k]: the largest
    {!Hugin_gg.Stroke.reach} of the pens of [p], mapped through the
    transforms within [p] and through [m]. Stamps within [p] keep their pens, so
    their scales do not change it. *)

val shows : Box2.t -> reach:float -> P2.t -> float -> Box2.t -> bool
(** [shows cut ~reach at s b] is [true] iff [b] scaled by [s], moved to [at] and
    grown by [reach] meets [cut]: an instance at [at] of scale [s] of a picture
    of box [b], whose pens reach [reach], may paint within [cut]. *)

val positions : Box2.t -> reach:float -> Box2.t -> Box2.t option
(** [positions cut ~reach b] is the box of the positions at which an instance of
    scale [1.] {!shows}, up to rounding: [cut] grown by [reach] and moved back
    by the corners of [b]; or [None] if that box is not finite. *)

val color : Color.t array option -> int -> own:(Color.t -> 'a) -> 'a -> 'a
(** [color cs i ~own inherited] is what paints a leaf of instance [i]: its own
    colour [own cs.(i)], or [inherited] if [cs] is [None]. *)
