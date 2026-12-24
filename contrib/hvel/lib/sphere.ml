(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

let read s = Kind.read Kind.sphere s
let weight s = Algebra.coefficient [ Origin ] s

(* From the center to [p], times the weight. For a plane, its normal. *)
let outward s p =
  Nx.sub (Numbers.scale (Numbers.item 4 s) p) (Numbers.part 0 3 s)

(* Building *)

let of_point p =
  let p = Kind.(one "Sphere.of_point" point p) in
  Kind.(write sphere (Conversions.of_point p))

let of_plane p =
  let p = Kind.(one "Sphere.of_plane" plane p) in
  let p = Kind.(read plane p) in
  Kind.write Kind.sphere Algebra.(-p)

(* Every sum of the point and the plane touches the plane at the point. *)
let of_surface ~point:p ~normal ~curvature =
  let p, normal, curvature =
    Kind.(three "Sphere.of_surface" point p vector normal number curvature)
  in
  let plane = Conversions.across (Numbers.unit normal) p in
  let p = Conversions.of_point p in
  Kind.write Kind.sphere Algebra.((of_number curvature * p) - plane)

let around center square_radius =
  let half = Algebra.of_number (Nx.mul_s square_radius 0.5) in
  let center = Conversions.of_point center in
  Kind.(write sphere Algebra.(center - (half * blade [ Infinity ])))

let make ~center ~radius =
  let center, radius = Kind.(two "Sphere.make" point center number radius) in
  around center (Nx.square radius)

(* The center [p + x] is as far from the other points as from [p]. *)
let through p q r s =
  let p, q, r, s =
    Kind.(four "Sphere.through" point p point q point r point s)
  in
  let halfway q = Numbers.halfway (Nx.sub q p) in
  let x = Numbers.solve (halfway q) (halfway r) (halfway s) in
  around (Nx.add p x) (Numbers.square x)

let move m s = Kind.move "Sphere.move" Kind.sphere m s
let scale s factor = Kind.scale "Sphere.scale" Kind.sphere s factor
let normalize s = Kind.normalize "Sphere.normalize" Kind.sphere s

(* Reading *)

let center s = Conversions.to_point (read Kind.(one "Sphere.center" sphere s))
let square_radius s = Nx.div (Algebra.norm2 s) (Nx.square (weight s))

let radius s =
  Numbers.root (square_radius (read Kind.(one "Sphere.radius" sphere s)))

let curvature s =
  let s = Kind.(one "Sphere.curvature" sphere s) in
  let n2 = Algebra.norm2 (read s) in
  let ok = Nx.greater_s n2 0. in
  Numbers.quotient ok (Numbers.item 4 s) (Numbers.root n2)

(* At the center every direction is a normal. *)
let normal_at s p =
  let s, p = Kind.(two "Sphere.normal_at" sphere s point p) in
  let v = outward s p in
  let center = Nx.equal_s (Numbers.square v) 0. in
  let v = Algebra.(where center (blade [ E 3 ]) (Kind.read Kind.vector v)) in
  Numbers.unit (Kind.write Kind.vector v)

(* Measures *)

let inner_product s t =
  let s, t = Kind.(two "Sphere.inner_product" sphere s sphere t) in
  Algebra.inner (read s) (read t)

(* With [d] and [r] the weight times the distance to the center and the radius,
   the distance is [(d - r) / weight]. A plane has weight 0 and [d = r]. As [d²
   - r²] is [-2 weight (s · p)], the distance is also [-2 (s · p) / (d + r)].
   The first loses digits where [d] and [r] are close, and the second where [r]
   is small beside [d], as for a point. *)
let signed_distance s p =
  let s, p = Kind.(two "Sphere.signed_distance" sphere s point p) in
  let element = read s in
  let weight = weight element in
  let d = Numbers.norm (outward s p) in
  let r = Numbers.root (Algebra.norm2 element) in
  let product = Algebra.inner element (Conversions.of_point p) in
  let close = Nx.greater (Nx.mul_s r 2.) d in
  Nx.where close
    (Numbers.quotient close (Nx.mul_s product (-2.)) (Nx.add d r))
    (Numbers.quotient (Nx.logical_not close) (Nx.sub d r) weight)

let closest s p =
  let s, p = Kind.(two "Sphere.closest" sphere s point p) in
  Nx.sub p (Numbers.scale (signed_distance s p) (normal_at s p))

(* Meetings *)

(* The circle of radius 1 around the origin across the z axis. *)
let some_circle () =
  let open Algebra in
  blade [ E 3; Origin ] - (of_float 0.5 * blade [ E 3; Infinity ])

(* The circle is [s ∧ t], whose terms are products of two positions that cancel.
   Far from the origin their rounding hides the circle. The plane [n = w' s - w
   t] that holds it, for the weights [w] and [w'] of [s] and [t], subtracts the
   positions first. It has no part on the origin.

   Two planes have [n = 0], and so do spheres around one center, up to the
   rounding of [w' s] and [w t]. As [n ∧ s] is [w (s ∧ t)] and [n ∧ t] is [w' (s
   ∧ t)], [n] cuts either sphere in the circle, turned around where the weight
   of that sphere is negative. Times the weight it is never turned. [n] cuts the
   sphere whose center is nearer to the origin, which has smaller numbers and is
   no plane. It misses where its distance to that center is greater than the
   radius. Both are compared times the weight. *)
let meet s t =
  let s, t = Kind.(two "Sphere.meet" sphere s sphere t) in
  let s = read s and t = read t in
  let flat a = Algebra.without [ [ Origin ] ] a in
  let ws = Algebra.(flat (of_number (weight t) * s)) in
  let wt = Algebra.(flat (of_number (weight s) * t)) in
  let n = Algebra.(ws - wt) in
  let n2 = Algebra.norm2 n in
  let s2 = Algebra.norm2 ws and t2 = Algebra.norm2 wt in
  let rounding = Nx.mul_s (Nx.add s2 t2) (Numbers.least_sine n2 ** 2.) in
  let concentric = Nx.less_equal n2 rounding in
  let length = Nx.sqrt (Nx.where concentric (Nx.ones_like n2) n2) in
  let n = Algebra.(of_number (Nx.recip length) * n) in
  let nearer = Algebra.where (Nx.less_equal s2 t2) s t in
  let distance = Algebra.inner n nearer in
  let apart = Nx.greater (Nx.square distance) (Algebra.norm2 nearer) in
  let hit = Nx.logical_not (Nx.logical_or concentric apart) in
  let cut = Algebra.(wedge n (of_number (weight nearer) * nearer)) in
  let c = Algebra.where hit cut (some_circle ()) in
  (~circle:(Conversions.to_circle c), ~hit)
