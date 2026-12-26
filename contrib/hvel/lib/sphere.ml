(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

let read s = Kind.read Kind.sphere s
let weight s = Algebra.coefficient [ Origin ] s
let axis x = Nx.unsqueeze ~axes:[ -1 ] x

let tiny x =
  let eps = (Nx.Dtype.float_format (Nx.dtype x)).epsilon in
  eps *. eps

(* Building *)

let of_point p =
  let p = Kind.(one "Sphere.of_point" point p) in
  Kind.(write sphere (Conversions.of_point p))

let of_plane p =
  let p = Kind.(one "Sphere.of_plane" plane p) in
  let p = Kind.(read plane p) in
  Kind.write Kind.sphere Algebra.(-p)

let of_surface ~point:p ~normal ~curvature =
  let p, normal, curvature =
    Kind.(three "Sphere.of_surface" point p vector normal number curvature)
  in
  let n = Numbers.unit normal in
  let v = Nx.sub (Numbers.scale curvature p) n in
  let k =
    Nx.sub
      (Nx.mul_s (Nx.mul curvature (Numbers.square p)) 0.5)
      (Nx.vecdot p n)
  in
  let k, curvature =
    match Nx.broadcast_arrays [ k; curvature ] with
    | [ k; curvature ] -> (k, curvature)
    | _ -> assert false
  in
  Nx.concatenate ~axis:(-1) [ v; axis k; axis curvature ]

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

let scale s factor =
  let s, factor = Kind.(two "Sphere.scale" sphere s number factor) in
  let o = Nx.ones_like factor in
  let weights = Nx.stack ~axis:(-1) [ o; o; o; factor; Nx.recip factor ] in
  Nx.mul s weights

(* In the orthonormal coordinates [o4 = k - w / 2] and [o5 = k + w / 2],
   [norm2 s = |v|² + o4² - o5²]. Where that is positive, dividing by its root
   keeps the surface; otherwise [(v, o4)] is scaled onto the sphere
   [|v'|² + o4'² = 1 + o5²], falling back to [+z] at [v = o4 = 0]. *)
let normalize_by f s =
  let s = Kind.one f Kind.sphere s in
  let v = Numbers.part 0 3 s in
  let k = Numbers.item 3 s in
  let w = Numbers.item 4 s in
  let o4 = Nx.sub k (Nx.mul_s w 0.5) in
  let o5 = Nx.add k (Nx.mul_s w 0.5) in
  let u4_sq = Nx.add (Numbers.square v) (Nx.square o4) in
  let o5_sq = Nx.square o5 in
  (* Compute norm2 via Algebra to avoid O(d^4) cancellation in o4^2 - o5^2. *)
  let n2 = Algebra.norm2 (read s) in
  let eps2 = tiny s in
  let spacelike = Nx.greater_s n2 eps2 in
  let safe_n2 = Nx.where spacelike n2 (Nx.ones_like n2) in
  let radial = Numbers.scale (Nx.recip (Nx.sqrt safe_n2)) s in
  let has_u4 = Nx.greater_s u4_sq eps2 in
  let safe_u4_sq = Nx.where has_u4 u4_sq (Nx.ones_like u4_sq) in
  let r_target = Nx.sqrt (Nx.add_s o5_sq 1.) in
  let scale4 = Nx.div r_target (Nx.sqrt safe_u4_sq) in
  let z = Nx.zeros_like o5 in
  let fallback_v = Nx.stack ~axis:(-1) [ z; z; r_target ] in
  let v' = Nx.where (axis has_u4) (Numbers.scale scale4 v) fallback_v in
  let o4' = Nx.where has_u4 (Nx.mul o4 scale4) z in
  let k' = axis (Nx.mul_s (Nx.add o4' o5) 0.5) in
  let w' = axis (Nx.sub o5 o4') in
  let cone_proj = Nx.concatenate ~axis:(-1) [ v'; k'; w' ] in
  Nx.where (axis spacelike) radial cone_proj

let normalize s = normalize_by "Sphere.normalize" s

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

let normal_at s p =
  let s, p = Kind.(two "Sphere.normal_at" sphere s point p) in
  let v = Numbers.part 0 3 s in
  let w = Numbers.item 4 s in
  let g = Nx.sub (Numbers.scale w p) v in
  let g2 = Numbers.square g in
  let has = Nx.greater_s g2 (tiny s) in
  let safe_g2 = Nx.where has g2 (Nx.ones_like g2) in
  let z = Nx.zeros_like g2 in
  let fallback = Nx.stack ~axis:(-1) [ z; z; Nx.ones_like g2 ] in
  Nx.where (axis has) (Numbers.scale (Nx.recip (Nx.sqrt safe_g2)) g) fallback

(* For a unit-norm sphere [(v, k, w)], [|v|² - 1 = 2 k w], so the signed step
   [(|v| - 1) / w] from the origin along [v / |v|] is [2 k / (|v| + 1)], which
   stays finite at [w = 0]. *)
let closest s =
  let s = normalize_by "Sphere.closest" s in
  let v = Numbers.part 0 3 s in
  let k = Numbers.item 3 s in
  let v2 = Numbers.square v in
  let has_v = Nx.greater_s v2 (tiny s) in
  let v_norm =
    Nx.where has_v
      (Nx.sqrt (Nx.where has_v v2 (Nx.ones_like v2)))
      (Nx.zeros_like v2)
  in
  let safe_v_norm = Nx.where has_v v_norm (Nx.ones_like v_norm) in
  let z = Nx.zeros_like v_norm in
  let fallback = Nx.stack ~axis:(-1) [ z; z; Nx.ones_like v_norm ] in
  let dir =
    Nx.where (axis has_v) (Numbers.scale (Nx.recip safe_v_norm) v) fallback
  in
  let t = Nx.div (Nx.mul_s k 2.) (Nx.add_s v_norm 1.) in
  Numbers.scale t dir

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
  let d = Numbers.norm (Nx.sub (Numbers.scale weight p) (Numbers.part 0 3 s)) in
  let r = Numbers.root (Algebra.norm2 element) in
  let product = Algebra.inner element (Conversions.of_point p) in
  let close = Nx.greater (Nx.mul_s r 2.) d in
  Nx.where close
    (Numbers.quotient close (Nx.mul_s product (-2.)) (Nx.add d r))
    (Numbers.quotient (Nx.logical_not close) (Nx.sub d r) weight)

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
