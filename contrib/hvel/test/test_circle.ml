(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Windtrap
open Hvel
open Space

let z = (0., 0., 1.)
let ring = circle (0., 0., 1.) z 2.

let building =
  [
    test "make" (fun () ->
        (* The products of (0, 0, 1, 1, 0) and (0, 0, 1, -1.5, 1). *)
        let c =
          Circle.make
            ~center:(tensor [ 0.; 0.; 1. ])
            ~normal:(tensor [ 0.; 0.; 3. ])
            ~radius:(scalar 2.)
        in
        check 0. [| 0.; 0.; 0.; 0.; 0.; 0.; 0.; -2.5; 1.; 1. |] c;
        check 0. [| 0.; 0.; 1. |] (Circle.center c);
        check 0. [| 0.; 0.; 1. |] (Circle.normal c);
        check 0. [| 2. |] (Circle.radius c));
    prop "center, normal and radius read what make was given"
      (Gen.triple place direction size) (fun (p, n, r) ->
        let c =
          Circle.make ~center:(of_v p) ~normal:(of_v n) ~radius:(scalar r)
        in
        same 1e-13 (circle p n r) c;
        same 1e-13 (of_v p) (Circle.center c);
        same 1e-14 (of_v (unit n)) (Circle.normal c);
        check 1e-11 [| r |] (Circle.radius c));
    prop "any sphere that cuts the plane in the circle gives its numbers"
      (Gen.quad place direction size size) (fun (p, n, r, height) ->
        let up = height *: unit n in
        let r' = Float.sqrt ((r *. r) +. (height *. height)) in
        let ~circle:c, ~hit =
          Plane.meet_sphere (plane p n) (sphere (p +: up) r')
        in
        is_hit true hit;
        same 1e-11 (circle p n r) c);
    test "through turns counterclockwise seen from its normal" (fun () ->
        let p = tensor [ 2.; 0.; 1. ] and q = tensor [ 0.; 2.; 1. ] in
        let r = tensor [ -2.; 0.; 1. ] in
        same 1e-15 ring (Circle.through p q r);
        same 1e-15 (circle (0., 0., 1.) (0., 0., -1.) 2.) (Circle.through p r q));
    prop "a circle through three points holds them"
      (Gen.triple place place place) (fun (p, q, r) ->
        assume (length (cross (q -: p) (r -: p)) > 0.5);
        let c = Circle.through (of_v p) (of_v q) (of_v r) in
        List.iter
          (fun x -> check 1e-7 [| 0. |] (Circle.distance c (of_v x)))
          [ p; q; r ];
        same 1e-10 (Circle.normal c) (of_v (unit (cross (q -: p) (r -: p)))));
    prop "a moved circle is around the moved center"
      (Gen.quad rigid place direction size) (fun (m, p, n, r) ->
        same 1e-11
          (circle (apply m p) (turn m n) r)
          (Circle.move (motion m) (circle p n r)));
  ]

let distances =
  [
    test "distance is to the curve" (fun () ->
        (* 4 over the plane, and 3 outside the circle within it. *)
        check 0. [| 5. |] (Circle.distance ring (tensor [ 5.; 0.; 5. ]));
        check 0. [| 1. |] (Circle.distance ring (tensor [ 0.; -1.; 1. ])));
    prop "it is the least over the points of the circle"
      (Gen.quad place direction size place) (fun (p, n, r, x) ->
        let n = unit n in
        let y = x -: p in
        let flat = y -: (dot n y *: n) in
        assume (length flat > 0.1);
        let nearest = p +: (r *: unit flat) in
        check 1e-11
          [| length (x -: nearest) |]
          (Circle.distance (circle p n r) (of_v x)));
    test "its gradient on the axis and on the curve" (fun () ->
        let gradient x = Rune.grad' (Circle.distance ring) (tensor x) in
        check 0. [| 2. |] (Circle.distance ring (tensor [ 0.; 0.; 1. ]));
        check 0. [| 0.; 0.; 0. |] (gradient [ 0.; 0.; 1. ]);
        check 0. [| 0. |] (Circle.distance ring (tensor [ 0.; 2.; 1. ]));
        check 0. [| 0.; 0.; 0. |] (gradient [ 0.; 2.; 1. ]);
        finite "by the circle"
          (Rune.grad' (fun c -> Circle.distance c (tensor [ 0.; 2.; 1. ])) ring));
  ]

(* Ten numbers of size 1. *)
let noise = Gen.array ~size:(Gen.constant 10) (Gen.float_range (-1.) 1.)
let perturbed c eps xs = Nx.add c (Nx.mul_s (Nx.create f64 [| 10 |] xs) eps)

(* Whether ten numbers are those of the circle they are read as. *)
let is_circle eps c =
  same eps c
    (Circle.make ~center:(Circle.center c) ~normal:(Circle.normal c)
       ~radius:(Circle.radius c))

let normalizing =
  [
    prop "normalize leaves a circle" (Gen.triple place direction size)
      (fun (p, n, r) ->
        let c = circle p n r in
        same 1e-10 c (Circle.normalize c);
        same 1e-10 c (Circle.normalize (Nx.mul_s c 3.)));
    prop "it makes a circle of numbers close to one"
      (Gen.quad place direction size noise) (fun (p, n, r, xs) ->
        assume (r > 0.5);
        let c = circle p n r in
        let raw = perturbed c 1e-3 xs in
        let d = Circle.normalize raw in
        is_circle 1e-9 d;
        same 1e-9 d (Circle.normalize d);
        same 0.5 c d);
    prop "it commutes with move"
      (Gen.quad rigid (Gen.pair place direction) size noise)
      (fun (m, (p, n), r, xs) ->
        assume (r > 0.5);
        let raw = perturbed (circle p n r) 1e-3 xs and m = motion m in
        same 1e-8
          (Circle.move m (Circle.normalize raw))
          (Circle.normalize (Circle.move m raw)));
    test "a mean of circles" (fun () ->
        (* Two rings of one axis, 2 apart. *)
        let mean =
          Nx.mul_s
            (Nx.add (circle (0., 0., 0.) z 2.) (circle (0., 0., 2.) z 2.))
            0.5
        in
        let c = Circle.normalize mean in
        is_circle 1e-14 c;
        check 1e-14 [| 0.; 0.; 1. |] (Circle.center c);
        check 1e-14 [| 0.; 0.; 1. |] (Circle.normal c));
  ]

let () =
  exit
    (run "hvel circle"
       [
         group "building" building;
         group "distance" distances;
         group "normalize" normalizing;
       ])
