(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

let invalid_argf fmt = Format.kasprintf invalid_arg fmt

type t = { name : string; blades : Algebra.basis }

(* The kinds *)

let axes = Algebra.[ [ E 1 ]; [ E 2 ]; [ E 3 ] ]
let turns = Algebra.[ [ E 2; E 3 ]; [ E 3; E 1 ]; [ E 1; E 2 ] ]
let shifts = List.map (fun v -> v @ [ Algebra.Infinity ]) axes

(* A turn by the angle [a] about the line [l] is [cos (a / 2) - sin (a / 2) l],
   so a quaternion's [x], [y] and [z] lie on the opposites of [turns]. *)
let quaternions = Algebra.[ []; [ E 3; E 2 ]; [ E 1; E 3 ]; [ E 2; E 1 ] ]

(* A shift by [t] is [1 - t Infinity / 2]. Its product with a turn [q] is [q]
   and, on these blades, the quaternion [(0, t) q / 2]. *)
let slides =
  Algebra.
    [
      [ Infinity; E 1; E 2; E 3 ];
      [ Infinity; E 1 ];
      [ Infinity; E 2 ];
      [ Infinity; E 3 ];
    ]

let pairs =
  let vectors = Algebra.[ E 1; E 2; E 3; Infinity; Origin ] in
  List.filter (fun b -> List.length b = 2) (Algebra.blades vectors)

let number = { name = "a number"; blades = [] }
let point = { name = "a point"; blades = axes }
let vector = { name = "a vector"; blades = axes }
let turn = { vector with blades = turns }
let shift = { vector with blades = shifts }
let line = { name = "a line"; blades = turns @ shifts }
let twist = { line with name = "a twist" }
let plane = { name = "a plane"; blades = axes @ [ [ Infinity ] ] }
let sphere = { name = "a sphere"; blades = plane.blades @ [ [ Origin ] ] }
let circle = { name = "a circle"; blades = pairs }
let quaternion = { name = "a quaternion"; blades = quaternions }
let motion = { name = "a motion"; blades = quaternions @ slides }

(* Arguments *)

let batch ~by (kind, x) =
  let shape = Nx.shape x in
  let n = List.length kind.blades and last = Array.length shape - 1 in
  if n = 0 then shape
  else if last < 0 || shape.(last) <> n then
    invalid_argf "%s: %s has %d numbers on its last axis, got %a" by kind.name n
      Nx.pp_shape shape
  else Array.sub shape 0 last

let check_two ~by a b =
  match Nx.broadcast_shapes [ batch ~by a; batch ~by b ] with
  | _ -> ()
  | exception Invalid_argument _ ->
      let pp ppf (kind, x) =
        Format.fprintf ppf "%s of shape %a" kind.name Nx.pp_shape (Nx.shape x)
      in
      invalid_argf "%s: %a and %a do not broadcast" by pp a pp b

(* Shapes broadcast together where each two of them do. *)
let rec check_batches ~by = function
  | [] -> ()
  | a :: others ->
      List.iter (check_two ~by a) others;
      check_batches ~by others

let check f args =
  let by = "Hvel." ^ f in
  List.iter (fun a -> ignore (batch ~by a)) args;
  check_batches ~by args

(* A function reads an argument in several operations, and the first would end a
   donated one. *)
let lent f (_, x) = Nx.Prim.lent ~by:("Hvel." ^ f) x

let one f a =
  check f [ a ];
  lent f a

let two f a b =
  check f [ a; b ];
  (lent f a, lent f b)

let three f a b c =
  check f [ a; b; c ];
  (lent f a, lent f b, lent f c)

let four f a b c d =
  check f [ a; b; c; d ];
  (lent f a, lent f b, lent f c, lent f d)

let several f args =
  check f args;
  List.map (lent f) args

(* Numbers *)

let batch_axes x = List.init (Nx.ndim x - 1) (fun _ -> Nx.A)
let part i j x = Nx.slice (batch_axes x @ [ Nx.R (i, j) ]) x
let item i x = Nx.slice (batch_axes x @ [ Nx.I i ]) x

(* Elements *)

let read kind x = Algebra.read kind.blades x
let write kind a = Algebra.write kind.blades a
let over a x = Algebra.(of_number (Nx.recip x) * a)

(* [infinity ⌋ (u ∧ v)] is [(infinity · u) v - (infinity · v) u], which is [u]
   for a plane [u] and a sphere [v] of weight 1. *)
let carrier c = Algebra.(grade 1 (blade [ Infinity ] * c))

module Conversions = struct
  let read_checked f kind x = read kind (one f (kind, x))
  let of_motion m = read_checked "Algebra.of_motion" motion m
  let of_line l = read_checked "Algebra.of_line" line l
  let of_plane p = read_checked "Algebra.of_plane" plane p
  let of_sphere s = read_checked "Algebra.of_sphere" sphere s
  let of_circle c = read_checked "Algebra.of_circle" circle c

  let of_point p =
    let p = one "Algebra.of_point" (point, p) in
    let half_square = Nx.mul_s (Nx.vecdot p p) 0.5 in
    let open Algebra in
    read axes p
    + (of_number half_square * blade [ Infinity ])
    + blade [ Origin ]

  (* [a], whose part [b] has the scale, on the blades of a kind at scale 1. *)
  let scaled ~by kind b a =
    Algebra.write_by ~by kind.blades (over a (Nx.sqrt (Algebra.norm2 ~by b)))

  let to_motion a = scaled ~by:"Hvel.Algebra.to_motion" motion a a
  let to_line a = scaled ~by:"Hvel.Algebra.to_line" line a a
  let to_plane a = scaled ~by:"Hvel.Algebra.to_plane" plane a a
  let to_circle a = scaled ~by:"Hvel.Algebra.to_circle" circle (carrier a) a

  let to_sphere a =
    Algebra.write_by ~by:"Hvel.Algebra.to_sphere" sphere.blades a

  let to_point a =
    let by = "Hvel.Algebra.to_point" in
    let weight = Algebra.coefficient ~by [ Origin ] a in
    let position = Algebra.without [ [ Infinity ]; [ Origin ] ] a in
    Algebra.write_by ~by axes (over position weight)
end

(* Motions of objects *)

let move f kind m x =
  let m, x = two f (motion, m) (kind, x) in
  write kind (Algebra.sandwich (read motion m) (read kind x))

let normalize f kind x =
  let a = read kind (one f (kind, x)) in
  let square = Algebra.(a * reverse a) in
  let s = Algebra.(to_number (grade 0 square)) in
  let half = over Algebra.(of_float 0.5 * grade 4 square) s in
  write kind (over Algebra.(a - (a * half)) (Nx.sqrt s))

(* The point at the end of [x] from the origin. *)
let carried m x =
  let open Algebra in
  let ends = [ [ Infinity ]; [ Origin ] ] in
  write axes (without ends (sandwich m (x + blade [ Origin ])))
