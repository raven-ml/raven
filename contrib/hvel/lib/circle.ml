(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

let circle c = (Kind.circle, c)
let point p = (Kind.point, p)
let number x = (Kind.number, x)
let read c = Kind.read Kind.circle c

(* Building *)

(* The plane of the circle and the sphere of its center and radius. *)
let cut p s =
  let p = Kind.Conversions.of_plane p and s = Kind.Conversions.of_sphere s in
  Kind.(write circle (Algebra.wedge p s))

let make ~center ~normal ~radius =
  let center, normal, radius =
    Kind.three "Circle.make" (point center) (Kind.vector, normal)
      (number radius)
  in
  cut (Plane.make ~point:center ~normal) (Sphere.make ~center ~radius)

(* The center [p + x] is as far from [q] and [r] as from [p], as in
   [Sphere.through], and [x] is across the normal. *)
let through p q r =
  let p, q, r = Kind.three "Circle.through" (point p) (point q) (point r) in
  let a = Nx.sub q p and b = Nx.sub r p in
  let normal = Nx.cross a b in
  let halfway a = (a, Nx.mul_s (Vector.square a) 0.5) in
  let x =
    Vector.solve (halfway a) (halfway b)
      (normal, Nx.zeros_like (Vector.square normal))
  in
  let center = Nx.add p x in
  cut
    (Plane.make ~point:center ~normal)
    (Sphere.make ~center ~radius:(Vector.norm x))

let move m c = Kind.move "Circle.move" Kind.circle m c

(* Reading *)

(* The image of infinity is the center. *)
let center_part c =
  let c = read c in
  Kind.Conversions.to_point Algebra.(sandwich c (blade [ Infinity ]))

let normal_part c =
  let plane = Kind.carrier (read c) in
  Algebra.(write Kind.axes (without [ [ Infinity ] ] plane))

let radius_part c =
  Vector.root (Algebra.norm2 ~by:"Hvel.Circle.radius" (read c))

let center c = center_part (Kind.one "Circle.center" (circle c))
let normal c = normal_part (Kind.one "Circle.normal" (circle c))
let radius c = radius_part (Kind.one "Circle.radius" (circle c))

(* The height over the plane of [c] and the distance to [c] within it. *)
let distance c p =
  let c, p = Kind.two "Circle.distance" (circle c) (point p) in
  let n = normal_part c and x = Nx.sub p (center_part c) in
  let height = Nx.vecdot n x in
  let along = Vector.norm (Nx.sub x (Vector.scale height n)) in
  let within = Nx.sub along (radius_part c) in
  Vector.root (Nx.add (Nx.square height) (Nx.square within))

(* Free numbers *)

(* Of [B² = S + Q], where [S] is a number and [Q] has grade 4, [Q²] is a number.
   [B] is the sum of two blades that commute, and for [D = √(S² - Q²)] the one
   of the most negative square, a circle, is [(Q B - (S - D) B) / 2D].

   Far from the origin the terms of the squares cancel, and their rounding hides
   what [B] lacks of a circle. They are therefore computed with the center of
   [B] moved to the origin. The center is finite wherever the result is. *)
let normalize c =
  let c = Kind.one "Circle.normalize" (circle c) in
  let center = center_part c in
  let b = read (move (Motion.of_translation (Nx.neg center)) c) in
  let square a = Algebra.(to_number (grade 0 (a * a))) in
  let s = square b and q = Algebra.(grade 4 (b * b)) in
  let d = Nx.sqrt (Nx.sub (Nx.square s) (square q)) in
  let b = Algebra.(grade 2 (q * b) + (of_number (Nx.sub d s) * b)) in
  move (Motion.of_translation center) (Kind.Conversions.to_circle b)
