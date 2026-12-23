(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

let read c = Kind.read Kind.circle c

(* Building *)

let make ~center ~normal ~radius =
  let center, normal, radius =
    Kind.(three "Circle.make" point center vector normal number radius)
  in
  let plane = Conversions.of_plane (Plane.make ~point:center ~normal) in
  let sphere = Conversions.of_sphere (Sphere.make ~center ~radius) in
  Kind.write Kind.circle (Algebra.wedge plane sphere)

(* The center [p + x] is as far from [q] and [r] as from [p], as in
   [Sphere.through], and [x] is across the normal. *)
let through p q r =
  let p, q, r = Kind.(three "Circle.through" point p point q point r) in
  let a = Nx.sub q p and b = Nx.sub r p in
  let normal = Nx.cross a b in
  let across = (normal, Nx.zeros_like (Numbers.square normal)) in
  let x = Numbers.(solve (halfway a) (halfway b) across) in
  make ~center:(Nx.add p x) ~normal ~radius:(Numbers.norm x)

let of_line l =
  let l = Kind.(one "Circle.of_line" line l) in
  Kind.write Kind.circle (Kind.read Kind.line l)

let move m c = Kind.move "Circle.move" Kind.circle m c

(* Scaling space by [factor] sends [(n, k, 0)] to [(n, factor * k, 0)] and
   [(c, h, 1)] to [(factor * c, factor² * h, 1)], preserving unit plane normal. *)
let scale c factor =
  let c, factor = Kind.(two "Circle.scale" circle c number factor) in
  let ones = Nx.ones_like factor in
  let sq = Nx.square factor in
  let weight = function
    | Algebra.[ E _; E _ ] | [ Infinity; Origin ] -> factor
    | [ E _; Infinity ] -> sq
    | [ E _; Origin ] -> ones
    | _ -> assert false
  in
  let weights =
    Nx.stack ~axis:(-1) (List.map weight (Kind.blades Kind.circle))
  in
  Nx.mul c weights

(* Reading *)

(* The image of infinity is the center. *)
let center_part c =
  let c = read c in
  Conversions.to_point Algebra.(sandwich c (blade [ Infinity ]))

let normal_part c =
  let plane = Conversions.carrier (read c) in
  Algebra.(write Kind.axes (without [ [ Infinity ] ] plane))

let radius_part c = Numbers.root (Algebra.norm2 (read c))
let center c = center_part Kind.(one "Circle.center" circle c)
let normal c = normal_part Kind.(one "Circle.normal" circle c)
let radius c = radius_part Kind.(one "Circle.radius" circle c)

(* The height over the plane of [c] and the distance to [c] within it. *)
let distance c p =
  let c, p = Kind.(two "Circle.distance" circle c point p) in
  let n = normal_part c and x = Nx.sub p (center_part c) in
  let height = Nx.vecdot n x in
  let along = Numbers.norm (Nx.sub x (Numbers.scale height n)) in
  let within = Nx.sub along (radius_part c) in
  Numbers.root (Nx.add (Nx.square height) (Nx.square within))

(* Free numbers *)

let normalize c =
  let c = Kind.(one "Circle.normalize" circle c) in
  let c = Conversions.to_circle (read c) in
  make ~center:(center_part c) ~normal:(normal_part c) ~radius:(radius_part c)
