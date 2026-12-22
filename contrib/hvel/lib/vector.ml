(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

let scale c v = Nx.mul (Nx.unsqueeze ~axes:[ -1 ] c) v

(* The derivative of a root is infinite at zero, so it reads 1 there. *)
let root x =
  let none = Nx.less_equal_s x 0. in
  Nx.where none (Nx.zeros_like x) (Nx.sqrt (Nx.where none (Nx.ones_like x) x))

let quotient ok a b =
  let q = Nx.div a (Nx.where ok b (Nx.ones_like b)) in
  Nx.where ok q (Nx.zeros_like q)

let square v = Nx.vecdot v v
let unit v = Nx.div v (Nx.unsqueeze ~axes:[ -1 ] (Nx.sqrt (square v)))
let norm v = root (square v)

(* By Cramer's rule. *)
let solve (a, x) (b, y) (c, z) =
  let bc = Nx.cross b c in
  let sum =
    Nx.add (scale x bc)
      (Nx.add (scale y (Nx.cross c a)) (scale z (Nx.cross a b)))
  in
  scale (Nx.recip (Nx.vecdot a bc)) sum

(* Dividing a vector by its length turns it by at most half an [epsilon], and a
   motion turns it by a few more. The rest is room. *)
let least_sine x = 8. *. (Nx.Dtype.float_format (Nx.dtype x)).epsilon

let move m v =
  let m, v = Kind.two "Vector.move" (Kind.motion, m) (Kind.vector, v) in
  let rotation = Kind.read Kind.quaternion (Kind.part 0 4 m) in
  Kind.(write vector (Algebra.sandwich rotation (read vector v)))

let length v = norm (Kind.one "Vector.length" (Kind.vector, v))
