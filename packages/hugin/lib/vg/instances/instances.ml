(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Hugin_gg
open Hugin_vg

let everywhere = Box2.v (-1e15) (-1e15) 2e15 2e15

let far =
  let e = Float.ldexp 1. 1000 in
  Box2.v (-.e) (-.e) (2. *. e) (2. *. e)

let mapped m box =
  try Option.map (Box2.transform m) (box ())
  with Invalid_argument _ -> Some everywhere

(* [uncut p] is [p] without its clips and tags. *)
let rec uncut (p : Picture.t) =
  match p with
  | Empty | Fill _ | Stroke _ | Glyphs _ | Image _ -> p
  | Group ps -> Picture.group (List.map uncut ps)
  | Clip { picture; _ } -> uncut picture
  | Transform { m; picture } -> Picture.transform m (uncut picture)
  | Opacity { opacity; picture } -> Picture.opacity opacity (uncut picture)
  | Tag { picture; _ } -> uncut picture
  | Stamp { picture; xs; ys; scales; fills; strokes } ->
      Picture.stamp ?fills ?strokes ?scales xs ys (uncut picture)

let extent ~scaled ~pen m p =
  let p = if scaled || pen > 1. then uncut p else p in
  mapped Affine.id (fun () -> Picture.bounds (Picture.transform m p))

let rec exists f (p : Picture.t) =
  f p
  ||
  match p with
  | Empty | Fill _ | Stroke _ | Glyphs _ | Image _ -> false
  | Group ps -> List.exists (exists f) ps
  | Clip { picture; _ }
  | Transform { picture; _ }
  | Opacity { picture; _ }
  | Tag { picture; _ }
  | Stamp { picture; _ } ->
      exists f picture

let rec fold_strokes f m (p : Picture.t) acc =
  match p with
  | Stroke { stroke; _ } -> f m stroke acc
  | Empty | Fill _ | Glyphs _ | Image _ -> acc
  | Group ps -> List.fold_left (fun acc p -> fold_strokes f m p acc) acc ps
  | Transform { m = m'; picture } ->
      (* A composition with no inverse, such as one beyond the range of floats,
         paints nothing in every renderer. *)
      let m = Affine.(m * m') in
      if Affine.invert m = None then acc else fold_strokes f m picture acc
  | Clip { picture; _ }
  | Opacity { picture; _ }
  | Tag { picture; _ }
  | Stamp { picture; _ } ->
      fold_strokes f m picture acc

let reach m k p =
  fold_strokes
    (fun m s r -> Float.max r (Stroke.reach s *. (k *. Affine.stretch m)))
    (Affine.linear m) p 0.

(* How far across, in pixels, rounding can make an overlap of two boxes that
   touch. *)
let least_overlap = 1e-9

(* [touch a0 a1 b0 b1] is [true] iff the intervals overlap by at most
   [least_overlap] with each extending past the other. An interval within the
   other overlaps it by its own length, which is no touch however short. *)
let touch a0 a1 b0 b1 =
  Float.min a1 b1 -. Float.max a0 b0 <= least_overlap
  && ((a0 < b0 && a1 < b1) || (b0 < a0 && b1 < a1))

let meets a b =
  match Box2.inter a b with
  | Some i
    when not
           (touch (Box2.minx a) (Box2.maxx a) (Box2.minx b) (Box2.maxx b)
           || touch (Box2.miny a) (Box2.maxy a) (Box2.miny b) (Box2.maxy b)) ->
      Some i
  | _ -> None

(* Boxes that touch paint nothing ([meets]), so the comparisons may be strict or
   not. *)
let shows cut ~reach at s b =
  let x = P2.x at and y = P2.y at in
  x +. (s *. Box2.minx b) -. reach <= Box2.maxx cut
  && x +. (s *. Box2.maxx b) +. reach >= Box2.minx cut
  && y +. (s *. Box2.miny b) -. reach <= Box2.maxy cut
  && y +. (s *. Box2.maxy b) +. reach >= Box2.miny cut

let positions cut ~reach b =
  let x0 = Box2.minx cut -. reach -. Box2.maxx b
  and y0 = Box2.miny cut -. reach -. Box2.maxy b in
  let x1 = Box2.maxx cut +. reach -. Box2.minx b
  and y1 = Box2.maxy cut +. reach -. Box2.miny b in
  if
    Float.is_finite x0 && Float.is_finite y0 && Float.is_finite x1
    && Float.is_finite y1
  then Some (Box2.of_pts (P2.v x0 y0) (P2.v x1 y1))
  else None

let color cs i ~own inherited =
  match cs with None -> inherited | Some cs -> own cs.(i)
