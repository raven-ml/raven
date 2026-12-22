(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Places *)

let batch_axes x = List.init (Nx.ndim x - 1) (fun _ -> Nx.A)
let part i j x = Nx.slice (batch_axes x @ [ Nx.R (i, j) ]) x
let item i x = Nx.slice (batch_axes x @ [ Nx.I i ]) x

(* Branches *)

(* The derivative of a root is infinite at zero, so it reads 1 there. *)
let root x =
  let none = Nx.less_equal_s x 0. in
  Nx.where none (Nx.zeros_like x) (Nx.sqrt (Nx.where none (Nx.ones_like x) x))

let quotient ok a b =
  let q = Nx.div a (Nx.where ok b (Nx.ones_like b)) in
  Nx.where ok q (Nx.zeros_like q)

(* Dividing a vector by its length turns it by at most half an [epsilon], and a
   motion turns it by a few more. The rest is room. *)
let least_sine x = 8. *. (Nx.Dtype.float_format (Nx.dtype x)).epsilon
let series_below = 0.05

(* Each branch reads an argument it is finite at, since the derivative of a
   choice is NaN where that of the branch not taken is infinite. *)
let with_series x terms closed =
  let below = Nx.less_s x series_below in
  let small = Nx.where below x (Nx.zeros_like x) in
  let large = Nx.where below (Nx.full_like x series_below) x in
  let add term sum = Nx.add_s (Nx.mul small sum) term in
  let series = List.fold_right add terms (Nx.zeros_like x) in
  Nx.where below series (closed large)

(* Vectors *)

let scale c v = Nx.mul (Nx.unsqueeze ~axes:[ -1 ] c) v
let square v = Nx.vecdot v v
let norm v = root (square v)
let unit v = Nx.div v (Nx.unsqueeze ~axes:[ -1 ] (Nx.sqrt (square v)))

(* By Cramer's rule. *)
let solve (a, x) (b, y) (c, z) =
  let bc = Nx.cross b c in
  let sum =
    Nx.add (scale x bc)
      (Nx.add (scale y (Nx.cross c a)) (scale z (Nx.cross a b)))
  in
  scale (Nx.recip (Nx.vecdot a bc)) sum

(* [x] is as far from [a] as from the origin where [a · x = |a|² / 2]. *)
let halfway a = (a, Nx.mul_s (square a) 0.5)
