(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

let sphere s = (Kind.sphere, s)
let point p = (Kind.point, p)
let read s = Kind.read Kind.sphere s
let weight ~by s = Algebra.coefficient ~by [ Origin ] s

(* Building *)

let of_point p =
  let p = Kind.one "Sphere.of_point" (point p) in
  Kind.(write sphere (Conversions.of_point p))

let of_plane p =
  let p = Kind.one "Sphere.of_plane" (Kind.plane, p) in
  let p = Kind.(read plane p) in
  Kind.write Kind.sphere Algebra.(-p)

let around center square_radius =
  let half = Algebra.of_number (Nx.mul_s square_radius 0.5) in
  let center = Kind.Conversions.of_point center in
  Kind.(write sphere Algebra.(center - (half * blade [ Infinity ])))

let make ~center ~radius =
  let center, radius =
    Kind.two "Sphere.make" (point center) (Kind.number, radius)
  in
  around center (Nx.square radius)

(* The center [p + x] is as far from [p + a] as from [p] where [a · x = |a|² /
   2]. *)
let through p q r s =
  let p, q, r, s =
    Kind.four "Sphere.through" (point p) (point q) (point r) (point s)
  in
  let halfway q =
    let a = Nx.sub q p in
    (a, Nx.mul_s (Vector.square a) 0.5)
  in
  let x = Vector.solve (halfway q) (halfway r) (halfway s) in
  around (Nx.add p x) (Vector.square x)

let move m s = Kind.move "Sphere.move" Kind.sphere m s

(* Reading *)

let center s =
  Kind.Conversions.to_point (read (Kind.one "Sphere.center" (sphere s)))

let square_radius s =
  let by = "Hvel.Sphere.radius" in
  Nx.div (Algebra.norm2 ~by s) (Nx.square (weight ~by s))

let radius s =
  Vector.root (square_radius (read (Kind.one "Sphere.radius" (sphere s))))

(* Measures *)

let inner_product s t =
  let s, t = Kind.two "Sphere.inner_product" (sphere s) (sphere t) in
  Algebra.inner ~by:"Hvel.Sphere.inner_product" (read s) (read t)

(* With [d] and [r] the weight times the distance to the center and the radius,
   the distance is [(d - r) / weight]. A plane has weight 0 and [d = r]. As [d²
   - r²] is [-2 weight (s · p)], the distance is also [-2 (s · p) / (d + r)].
   The first loses digits where [d] and [r] are close, and the second where [r]
   is small beside [d], as for a point. *)
let signed_distance s p =
  let by = "Hvel.Sphere.signed_distance" in
  let s, p = Kind.two "Sphere.signed_distance" (sphere s) (point p) in
  let element = read s in
  let weight = weight ~by element in
  let d = Vector.norm (Nx.sub (Vector.scale weight p) (Kind.part 0 3 s)) in
  let r = Vector.root (Algebra.norm2 ~by element) in
  let product = Algebra.inner ~by element (Kind.Conversions.of_point p) in
  let close = Nx.greater (Nx.mul_s r 2.) d in
  Nx.where close
    (Vector.quotient close (Nx.mul_s product (-2.)) (Nx.add d r))
    (Vector.quotient (Nx.logical_not close) (Nx.sub d r) weight)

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
   ∧ t)], [n] cuts both spheres in the circle. It cuts the one whose center is
   nearer to the origin, which has smaller numbers and is no plane. It misses
   where its distance to that center, a multiple of their inner product, is
   greater than the radius. *)
let meet s t =
  let by = "Hvel.Sphere.meet" in
  let s, t = Kind.two "Sphere.meet" (sphere s) (sphere t) in
  let s = read s and t = read t in
  let flat a = Algebra.without [ [ Origin ] ] a in
  let ws = Algebra.(flat (of_number (weight ~by t) * s)) in
  let wt = Algebra.(flat (of_number (weight ~by s) * t)) in
  let n = Algebra.(ws - wt) in
  let n2 = Algebra.norm2 ~by n in
  let s2 = Algebra.norm2 ~by ws and t2 = Algebra.norm2 ~by wt in
  let rounding = Nx.mul_s (Nx.add s2 t2) (Vector.least_sine n2 ** 2.) in
  let concentric = Nx.less_equal n2 rounding in
  let nearer = Algebra.where (Nx.less_equal s2 t2) s t in
  let apart =
    Nx.greater
      (Nx.square (Algebra.inner ~by n nearer))
      (Nx.mul n2 (Algebra.norm2 ~by nearer))
  in
  let hit = Nx.logical_not (Nx.logical_or concentric apart) in
  let c = Algebra.(where hit (wedge n nearer) (some_circle ())) in
  (~circle:(Kind.Conversions.to_circle c), ~hit)
