(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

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
    Algebra.invalid_argf "%s: %s has %d numbers on its last axis, got %a" by
      kind.name n Nx.pp_shape shape
  else Array.sub shape 0 last

let check_two ~by a b =
  match Nx.broadcast_shapes [ batch ~by a; batch ~by b ] with
  | _ -> ()
  | exception Invalid_argument _ ->
      let pp ppf (kind, x) =
        Format.fprintf ppf "%s of shape %a" kind.name Nx.pp_shape (Nx.shape x)
      in
      Algebra.invalid_argf "%s: %a and %a do not broadcast" by pp a pp b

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
let lent f x = Nx.Prim.lent ~by:("Hvel." ^ f) x

let one f k x =
  check f [ (k, x) ];
  lent f x

let two f k x l y =
  check f [ (k, x); (l, y) ];
  (lent f x, lent f y)

let three f k x l y m z =
  check f [ (k, x); (l, y); (m, z) ];
  (lent f x, lent f y, lent f z)

let four f k x l y m z n w =
  check f [ (k, x); (l, y); (m, z); (n, w) ];
  (lent f x, lent f y, lent f z, lent f w)

let several f k xs =
  check f (List.map (fun x -> (k, x)) xs);
  List.map (lent f) xs

(* Elements *)

let read kind x = Algebra.read kind.blades x
let blades kind = kind.blades
let write_by f kind a = Algebra.write_by ~by:("Hvel." ^ f) kind.blades a
let write kind a = Algebra.write kind.blades a

let move f kind m x =
  let m, x = two f motion m kind x in
  write kind (Algebra.sandwich (read motion m) (read kind x))

(* Scaling space by [c] takes [Infinity] to [c Infinity] and [Origin] to [Origin
   / c]. *)
let scale f kind x c =
  let x, c = two f kind x number c in
  let weight b =
    match (List.mem Algebra.Infinity b, List.mem Algebra.Origin b) with
    | true, false -> c
    | false, true -> Nx.recip c
    | true, true | false, false -> Nx.ones_like c
  in
  Nx.mul x (Nx.stack ~axis:(-1) (List.map weight kind.blades))

(* The square [a (reverse a)] is [s + p], where [s] is a number and [p] has
   grade 4 and square 0. The inverse of its root is [(1 - p / 2s) / √s], and [p]
   commutes with [a]. *)
let normalize f kind x =
  let a = read kind (one f kind x) in
  let square = Algebra.(a * reverse a) in
  let s = Algebra.(to_number (grade 0 square)) in
  let over x a = Algebra.(of_number (Nx.recip x) * a) in
  let half = over s Algebra.(of_float 0.5 * grade 4 square) in
  write kind (over (Nx.sqrt s) Algebra.(a - (a * half)))
