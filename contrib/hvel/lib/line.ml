(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

let direction_part l = Numbers.part 0 3 l
let moment_part l = Numbers.part 3 6 l
let axis x = Nx.unsqueeze ~axes:[ -1 ] x

(* Building *)

(* The twist that turns about the line is [d] and [p × d]. [d] is computed
   before it meets [p], since far from the origin a product of two positions
   whose terms are rounded loses their difference. *)
let along p d =
  let d = Numbers.unit d in
  Twist.make ~angular:d ~linear:(Nx.cross p d)

let make ~point:p ~direction =
  let p, d = Kind.(two "Line.make" point p vector direction) in
  along p d

let through p q =
  let p, q = Kind.(two "Line.through" point p point q) in
  along p (Nx.sub q p)

let move m l = Kind.move "Line.move" Kind.line m l

let scale l factor =
  let l, factor = Kind.(two "Line.scale" line l number factor) in
  let d = direction_part l in
  let m = Numbers.scale factor (moment_part l) in
  match Nx.broadcast_arrays [ d; m ] with
  | [ d; m ] -> Nx.concatenate ~axis:(-1) [ d; m ]
  | _ -> assert false

let normalize l = Kind.normalize "Line.normalize" Kind.line l
let direction l = direction_part Kind.(one "Line.direction" line l)

(* Points *)

(* [(x - p) × d] for any point [x] of [l]. *)
let offset l p = Nx.sub (moment_part l) (Nx.cross p (direction_part l))
let nearest l p = Nx.add p (Nx.cross (direction_part l) (offset l p))

let distance l p =
  let l, p = Kind.(two "Line.distance" line l point p) in
  Numbers.norm (offset l p)

let closest l p =
  let l, p = Kind.(two "Line.closest" line l point p) in
  nearest l p

(* The two points differ by a multiple of the common normal [c]. From the points
   [p] of [l] and [q] of [k], the first is at [p + t d] where [q - p - t d] is
   across [c × e], for the directions [d] and [e], so [t] is [(q - p) × e · c /
   |c|²]. *)
let closest_points l k =
  let l, k = Kind.(two "Line.closest_points" line l line k) in
  let d = direction_part l and e = direction_part k in
  let p = Nx.cross d (moment_part l) in
  let q = nearest k p in
  let c = Nx.cross d e in
  let c2 = Numbers.square c in
  let cross = Nx.greater_s c2 (Numbers.least_sine c ** 2.) in
  let t = Numbers.quotient cross (Nx.vecdot (Nx.cross (Nx.sub q p) e) c) c2 in
  let first = Nx.add p (Numbers.scale t d) in
  (~first, ~second:(nearest k first))

(* Meetings *)

(* For [x] on both, [n × (x × d) = (n · d) x - (n · x) d] and [n · x = k]. *)
let meet_plane l p =
  let l, p = Kind.(two "Line.meet_plane" line l plane p) in
  let d = direction_part l and n = Numbers.part 0 3 p in
  let slope = Nx.vecdot n d in
  let flat = Nx.less_equal_s (Nx.abs slope) (Numbers.least_sine slope) in
  let hit = Nx.logical_not flat in
  let x =
    Nx.add (Numbers.scale (Numbers.item 3 p) d) (Nx.cross n (moment_part l))
  in
  (~point:(Numbers.quotient (axis hit) x (axis slope)), ~hit)

let meet_sphere l s =
  let l, s = Kind.(two "Line.meet_sphere" line l sphere s) in
  let s = Kind.read Kind.sphere s in
  let plane = Nx.equal_s (Algebra.coefficient [ Origin ] s) 0. in
  (* A plane misses. It is computed at weight 1, where its center is finite. *)
  let s = Algebra.(where plane (s + blade [ Origin ]) s) in
  let center = Conversions.to_point s in
  let near = nearest l center in
  (* Half the chord is a side of the right triangle whose other side is from the
     center to [near], and whose hypotenuse is a radius. *)
  let half2 =
    Nx.sub (Sphere.square_radius s) (Numbers.square (Nx.sub near center))
  in
  let miss = Nx.logical_or plane (Nx.less_s half2 0.) in
  let half2 = Nx.where miss (Nx.zeros_like half2) half2 in
  let half = Numbers.scale (Numbers.root half2) (direction_part l) in
  ( ~enter:(Nx.sub near half),
    ~leave:(Nx.add near half),
    ~hit:(Nx.logical_not miss) )
