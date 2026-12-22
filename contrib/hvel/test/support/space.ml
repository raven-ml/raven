(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Windtrap

(* Tensors *)

let f64 = Nx.float64
let tensor xs = Nx.create f64 [| List.length xs |] (Array.of_list xs)
let scalar x = Nx.scalar f64 x
let floats x = Nx.to_array (Nx.cast f64 x)

let check ?msg eps expected x =
  equal ?msg (array (float (Float.max eps Float.min_float))) expected (floats x)

let same ?msg eps expected x = check ?msg eps (floats expected) x

let is_hit ?(msg = "hit") expected hit =
  equal ~msg bool expected (Nx.item [] hit)

let finite msg x =
  equal ~msg (list float_exact) []
    (List.filter (fun x -> not (Float.is_finite x)) (Array.to_list (floats x)))

let finite_derivatives msg f x y =
  finite (msg ^ ", by the first") (Rune.jacrev' (fun x -> f x y) x);
  finite (msg ^ ", by the second") (Rune.jacrev' (fun y -> f x y) y);
  let gradient f = Rune.grad' (fun x -> Nx.sum (f x)) in
  finite
    (msg ^ ", twice by the first")
    (Rune.jacfwd' (gradient (fun x -> f x y)) x);
  finite (msg ^ ", twice by the second") (Rune.jacfwd' (gradient (f x)) y)

let nan_all x =
  let xs = floats x in
  equal (array bool) (Array.map (fun _ -> true) xs) (Array.map Float.is_nan xs)

(* Vectors *)

type v = float * float * float

let list (x, y, z) = [ x; y; z ]
let of_v v = tensor (list v)
let ( +: ) (a, b, c) (x, y, z) = (a +. x, b +. y, c +. z)
let ( -: ) (a, b, c) (x, y, z) = (a -. x, b -. y, c -. z)
let ( *: ) s (x, y, z) = (s *. x, s *. y, s *. z)
let dot (a, b, c) (x, y, z) = (a *. x) +. (b *. y) +. (c *. z)

let cross (a, b, c) (x, y, z) =
  ((b *. z) -. (c *. y), (c *. x) -. (a *. z), (a *. y) -. (b *. x))

let length v = Float.sqrt (dot v v)
let unit v = 1. /. length v *: v

(* Rigid motions *)

type rigid = { axis : v; angle : float; shift : v }

let turn { axis; angle; _ } x =
  let d = unit axis in
  (cos angle *: x)
  +: (sin angle *: cross d x)
  +: ((1. -. cos angle) *. dot d x *: d)

let apply m x = turn m x +: m.shift

(* The numbers of each kind *)

let line_numbers p d =
  let d = unit d in
  list d @ list (cross p d)

let plane_numbers p n =
  let n = unit n in
  list n @ [ dot n p ]

let sphere_numbers c r = list c @ [ (dot c c -. (r *. r)) /. 2.; 1. ]

let circle_numbers c n r =
  let u = Array.of_list (plane_numbers c n @ [ 0. ]) in
  let v = Array.of_list (sphere_numbers c r) in
  let pairs =
    List.init 5 (fun i -> List.init (4 - i) (fun j -> (i, i + j + 1)))
  in
  List.map
    (fun (i, j) -> (u.(i) *. v.(j)) -. (u.(j) *. v.(i)))
    (List.concat pairs)

let line p d = tensor (line_numbers p d)
let plane p n = tensor (plane_numbers p n)
let sphere c r = tensor (sphere_numbers c r)
let circle c n r = tensor (circle_numbers c n r)

let motion_numbers { axis; angle; shift } =
  let w = cos (angle /. 2.) and q = sin (angle /. 2.) *: unit axis in
  let w' = -.dot shift q and q' = (w *: shift) +: cross shift q in
  (w :: list q) @ ((w' /. 2.) :: list (0.5 *: q'))

let motion m = tensor (motion_numbers m)

(* Drawn values *)

let place =
  let x = Gen.float_range (-3.) 3. in
  Gen.triple x x x

let direction = Gen.such_that (fun v -> length v > 0.3) place
let size = Gen.float_range 0.2 3.

let rigid =
  Gen.with_pp
    (fun ppf { axis = x, y, z; angle; shift = a, b, c } ->
      Format.fprintf ppf "%h around (%h, %h, %h), then (%h, %h, %h)" angle x y z
        a b c)
    Gen.(
      map
        (fun (axis, angle, shift) -> { axis; angle; shift })
        (triple direction (float_range (-6.) 6.) place))

(* Rounding *)

let far_scene n distance row =
  let state = Random.State.make [| 7; n |] in
  let uniform a b = a +. Random.State.float state (b -. a) in
  let rec direction () =
    let x = uniform (-1.) 1.
    and y = uniform (-1.) 1.
    and z = uniform (-1.) 1. in
    let v = (x, y, z) in
    if length v < 0.1 || length v > 1. then direction () else unit v
  in
  let scene _ =
    List.concat (row ~uniform ~direction (distance *: direction ()))
  in
  let rows = List.init n scene in
  let x = Nx.stack (List.map tensor rows) in
  Nx.cast f64 (Nx.cast Nx.float32 x)

let columns widths x =
  let ends = List.fold_left (fun l w -> (List.hd l + w) :: l) [ 0 ] widths in
  let starts = List.tl (List.rev (List.tl ends)) in
  Nx.split_at ~axis:(-1) starts x

let median_error a b =
  let gap = Nx.sub (Nx.cast f64 a) (Nx.cast f64 b) in
  let gap = if Nx.ndim gap = 1 then Nx.unsqueeze ~axes:[ -1 ] gap else gap in
  let errors = floats (Nx.vector_norm f64 ~axes:[ -1 ] gap) in
  Array.sort Float.compare errors;
  errors.(Array.length errors / 2)

type rounds = {
  center : (float, Nx.float64_elt, Nx.host) Nx.t;
  radius : (float, Nx.float64_elt, Nx.host) Nx.t;
  beside : (float, Nx.float64_elt, Nx.host) Nx.t;
  apart : (float, Nx.float64_elt, Nx.host) Nx.t;
  other : (float, Nx.float64_elt, Nx.host) Nx.t;
  normal : (float, Nx.float64_elt, Nx.host) Nx.t;
}

let rounds distance =
  let row ~uniform ~direction o =
    let step = uniform 0.5 1. *: direction () in
    let radii = [ uniform 1. 1.1; uniform 1. 1.1 ] in
    [ list o; radii; list (o +: step); list (o +: (6. *: step)) ]
    @ [ list (direction ()) ]
  in
  match columns [ 3; 1; 1; 3; 3; 3 ] (far_scene 1000 distance row) with
  | [ center; radius; other; beside; apart; normal ] ->
      let number x = Nx.squeeze ~axes:[ -1 ] x in
      {
        center;
        radius = number radius;
        beside;
        apart;
        other = number other;
        normal;
      }
  | _ -> fail "six columns"

let crossing s =
  let gap = Nx.sub s.center s.beside in
  let length = Nx.sqrt (Nx.vecdot gap gap) in
  (* From [beside] along the normal, by the law of cosines. *)
  let along =
    let squares = Nx.sub (Nx.square s.other) (Nx.square s.radius) in
    Nx.div (Nx.add (Nx.square length) squares) (Nx.mul_s length 2.)
  in
  let normal = Nx.div gap (Nx.unsqueeze ~axes:[ -1 ] length) in
  let step = Nx.mul (Nx.unsqueeze ~axes:[ -1 ] along) normal in
  let radius = Nx.sqrt (Nx.sub (Nx.square s.other) (Nx.square along)) in
  { s with center = Nx.add s.beside step; radius; normal }

let far name f =
  cases name [ 10.; 100.; 1000. ] ~id:string_of_float (fun distance ->
      f distance (rounds distance))

type map = { f : 'b. (float, 'b, Nx.host) Nx.t -> (float, 'b, Nx.host) Nx.t }

let holds_in_float32 msg { f } ~sizes x =
  let single = Nx.cast Nx.float32 x in
  let double = Nx.cast f64 single in
  let most x = Nx.item [] (Nx.max (Nx.abs x)) in
  let error expected x =
    most (Nx.sub (Nx.cast f64 x) expected) /. most expected
  in
  let holds what error =
    at_most ~msg:(msg ^ ", " ^ what) float_exact ~than:1e-4 error
  in
  holds "value" (error (f double) (f single));
  let by_size j = Nx.mul (Nx.cast f64 j) sizes in
  holds "derivatives"
    (error (by_size (Rune.jacrev' f double)) (by_size (Rune.jacrev' f single)))

let corners name f =
  let id (size, factor) = Printf.sprintf "size %g, factor %g" size factor in
  cases name ~id
    [ (1e-6, 1e-6); (1e-6, 1e6); (1e6, 1e-6); (1e6, 1e6) ]
    (fun (size, factor) -> f ~size ~factor)

let close ?(msg = "error") n x y =
  let { Nx.Dtype.epsilon; _ } = Nx.Dtype.float_format Nx.float32 in
  at_most ~msg float_exact ~than:(n *. epsilon) (median_error x y)
