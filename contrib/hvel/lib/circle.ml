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

let move m c = Kind.move "Circle.move" Kind.circle m c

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

(* Of [B² = S + Q], where [S] is a number and [Q] has grade 4, [Q²] is a number.
   [B] is the sum of two blades that commute, and for [D = √(S² - Q²)] the one
   of the most negative square, a circle, is [(Q B - (S - D) B) / 2D].

   Far from the origin the terms of the squares cancel, and their rounding hides
   what [B] lacks of a circle. They are therefore computed with the center of
   [B] moved to the origin. The center is finite wherever the result is. *)
let normalize c =
  let c = Kind.(one "Circle.normalize" circle c) in
  let center = center_part c in
  let b = read (move (Motion.of_translation (Nx.neg center)) c) in
  let square a = Algebra.(to_number (grade 0 (a * a))) in
  let s = square b and q = Algebra.(grade 4 (b * b)) in
  let d = Nx.sqrt (Nx.sub (Nx.square s) (square q)) in
  let b = Algebra.(grade 2 (q * b) + (of_number (Nx.sub d s) * b)) in
  move (Motion.of_translation center) (Conversions.to_circle b)
