(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

let read m = Kind.read Kind.motion m
let write a = Kind.write Kind.motion a

(* Building *)

(* The motion after following the twist [v] for one unit of time. *)
let follow v = Algebra.(exp (of_float (-0.5) * v))

let of_translation v =
  let v = Kind.(one "Motion.of_translation" vector v) in
  write (follow (Kind.read Kind.shift v))

(* The formula of [Kind.quaternions]. It is [follow (angle l)], since the
   element [l] of a line has square -1. *)
let turn_about l angle =
  let half = Nx.mul_s angle 0.5 in
  Algebra.(of_number (Nx.cos half) - (of_number (Nx.sin half) * l))

let around l ~angle =
  let l, angle = Kind.(two "Motion.around" line l number angle) in
  write (turn_about (Kind.read Kind.line l) angle)

let of_axis_angle ~axis ~angle =
  let axis, angle =
    Kind.(two "Motion.of_axis_angle" vector axis number angle)
  in
  write (turn_about (Kind.read Kind.turn (Numbers.unit axis)) angle)

let of_quaternion_wxyz q =
  let q = Kind.(one "Motion.of_quaternion_wxyz" quaternion q) in
  write (Kind.read Kind.quaternion (Numbers.unit q))

(* A quaternion [q] of the rotations of [a]. Each row of the matrix [4 q qᵀ] is
   a multiple of [q], and its entries are sums of those of the rotation. The row
   of the greatest diagonal entry, which is at least 1, is the furthest from
   zero. *)
let quaternion_of_matrix a =
  let batch = List.init (Nx.ndim a - 2) (fun _ -> Nx.A) in
  let a i j = Nx.slice (batch @ [ Nx.I i; Nx.I j ]) a in
  let stack = Nx.stack ~axis:(-1) in
  let open Nx.Infix in
  let trace i j k = a i i + a j j + a k k +$ 1. in
  let trace_but i j k = a i i - a j j - a k k +$ 1. in
  let ww = trace 0 1 2 and xx = trace_but 0 1 2 in
  let yy = trace_but 1 2 0 and zz = trace_but 2 0 1 in
  let wx = a 2 1 - a 1 2 and wy = a 0 2 - a 2 0 and wz = a 1 0 - a 0 1 in
  let xy = a 0 1 + a 1 0 and yz = a 1 2 + a 2 1 and zx = a 2 0 + a 0 2 in
  let rows =
    [
      [ ww; wx; wy; wz ];
      [ wx; xx; xy; zx ];
      [ wy; xy; yy; yz ];
      [ wz; zx; yz; zz ];
    ]
  in
  let rows = Nx.stack ~axis:(-2) (List.map stack rows) in
  let greatest = Nx.argmax ~axis:(-1) (stack [ ww; xx; yy; zz ]) in
  let row = Nx.unsqueeze ~axes:[ -2; -1 ] greatest in
  Numbers.unit
    (Nx.squeeze ~axes:[ -2 ] (Nx.take_along_axis ~axis:(-2) row rows))

let of_matrix a =
  let by = "Hvel.Motion.of_matrix" in
  let shape = Nx.shape a in
  let n = Array.length shape in
  let rows = if n < 2 then 0 else shape.(n - 2) in
  if (rows <> 3 && rows <> 4) || shape.(n - 1) <> 4 then
    Algebra.invalid_argf
      "%s: a matrix has 3 by 4 or 4 by 4 numbers on its last axes, got %a" by
      Nx.pp_shape shape;
  let a = Nx.Prim.lent ~by a in
  let last = Numbers.item 3 a in
  let shift = follow (Kind.read Kind.shift (Numbers.part 0 3 last)) in
  let turn = Kind.read Kind.quaternion (quaternion_of_matrix a) in
  write Algebra.(shift * turn)

(* Composing *)

let chain ms =
  let by = "Motion.chain" in
  match List.map read (Kind.several by Kind.motion ms) with
  | [] -> invalid_arg "Hvel.Motion.chain: the chain is empty"
  | m :: ms -> write (List.fold_left Algebra.( * ) m ms)

let inverse m =
  write (Algebra.reverse (read Kind.(one "Motion.inverse" motion m)))

let exp v =
  let v = Kind.(one "Motion.exp" twist v) in
  write (follow (Kind.read Kind.twist v))

(* The terms of each series of [log]. The largest error is that of a second
   derivative of the second series. The first term left out adds at most 12 · 11
   · 0.05¹⁰ / 109 = 1.2e-13 to the one by [sin² h]. The part of the motion that
   [sin² h] is the square of multiplies the series, so a second derivative by it
   has at most 4 · 0.05^1.5 = 0.045 times as much, 6e-15. *)
let log_terms = 12

(* The first term, and what each term is of the one before it. *)
let terms first ratio =
  let rec go k term =
    if k > log_terms then []
    else term :: go (k + 1) (term *. ratio (Float.of_int k))
  in
  go 1 first

(* [h / sin h] and [(1 - h cos h / sin h) / sin² h] for half an angle [h], as
   functions of [sin² h] away from half a turn. *)
let unturning ~sin2 ~cos =
  let ratio =
    let next k = (((2. *. k) -. 1.) ** 2.) /. (2. *. k *. ((2. *. k) +. 1.)) in
    Numbers.with_series sin2 (terms 1. next) (fun sin2 ->
        let sin = Nx.sqrt sin2 in
        Nx.div (Nx.atan2 sin cos) sin)
  in
  let rest =
    let next k = 2. *. k /. ((2. *. k) +. 3.) in
    Numbers.with_series sin2
      (terms (1. /. 3.) next)
      (fun sin2 -> Nx.div (Nx.rsub_s 1. (Nx.mul ratio cos)) sin2)
  in
  (ratio, rest)

(* The twist that [follow] takes to [m]. For [m = exp a], write [r] for the root
   of [-a²]. Then [m = cos r + a sin r / r], and [a] is the part [b] of [m] of
   grade 2 times [r / sin r], a function of [-b² = sin² r]. As in [Algebra.exp],
   [-b² = sin² h - b ∧ b] where [b ∧ b] has square 0, so a function [f] of it is
   [f (sin² h) - b ∧ b f' (sin² h)]. The equation [m (reverse m) = 1] gives [b ∧
   b = 2 cos h p], for [p] the part of [m] of grade 4, and [2 cos h f'] is [(1 -
   h cos h / sin h) / sin² h], which is finite at half a turn too. *)
let twist_of m =
  let cos m = Algebra.(to_number (grade 0 m)) in
  (* Of [m] and [-m], the one that turns by at most half a turn. *)
  let m =
    let ones = Nx.ones_like (cos m) in
    let sign = Nx.where (Nx.less_s (cos m) 0.) (Nx.neg ones) ones in
    Algebra.(of_number sign * m)
  in
  let b = Algebra.grade 2 m and p = Algebra.grade 4 m in
  let sin2 = Algebra.norm2 b in
  let ratio, rest = unturning ~sin2 ~cos:(cos m) in
  Algebra.(
    of_float (-2.) * ((of_number ratio * b) - (of_number rest * grade 2 (p * b))))

let log m =
  let m = Kind.(one "Motion.log" motion m) in
  Kind.write Kind.twist (twist_of (read m))

let interpolate a b t =
  let a, b, t = Kind.(three "Motion.interpolate" motion a motion b number t) in
  let a = read a and b = read b in
  let v = twist_of Algebra.(reverse a * b) in
  write Algebra.(a * follow (of_number t * v))

let normalize m = Kind.normalize "Motion.normalize" Kind.motion m

let scale_translation m factor =
  let m, factor =
    Kind.(two "Motion.scale_translation" motion m number factor)
  in
  let q = Numbers.part 0 4 m in
  let d = Numbers.scale factor (Numbers.part 4 8 m) in
  match Nx.broadcast_arrays [ q; d ] with
  | [ q; d ] -> Nx.concatenate ~axis:(-1) [ q; d ]
  | _ -> assert false

(* Reading *)

(* The image of the origin. *)
let position m = Point.moved m (Algebra.of_float 0.)
let translation m = position (read Kind.(one "Motion.translation" motion m))

let to_quaternion_wxyz m =
  Numbers.part 0 4 Kind.(one "Motion.to_quaternion_wxyz" motion m)

(* The columns are the images of the axes and of the origin, on the blades of
   the coordinates [(x, y, z, 1)]. *)
let to_matrix m =
  let m = Kind.(one "Motion.to_matrix" motion m) in
  let turn = Kind.read Kind.quaternion (Numbers.part 0 4 m) in
  let position = Kind.read Kind.point (position (read m)) in
  let axis v = Algebra.(sandwich turn (blade v)) in
  let origin = Algebra.(position + blade [ Origin ]) in
  let columns = List.map axis Kind.axes @ [ origin ] in
  let column = Algebra.write (Kind.axes @ [ [ Algebra.Origin ] ]) in
  Nx.stack ~axis:(-1) (List.map column columns)
