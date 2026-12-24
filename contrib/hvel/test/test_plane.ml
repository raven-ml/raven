(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Windtrap
open Hvel
open Space

let z = (0., 0., 1.)

(* Building *)

let building =
  [
    test "make" (fun () ->
        check 0. [| 0.; 0.; 1.; 2. |]
          (Plane.make
             ~point:(tensor [ 5.; 6.; 2. ])
             ~normal:(tensor [ 0.; 0.; 3. ])));
    test "through turns counterclockwise seen from its normal" (fun () ->
        let p = tensor [ 0.; 0.; 1. ] in
        let q = tensor [ 2.; 0.; 1. ] and r = tensor [ 0.; 3.; 1. ] in
        check 0. [| 0.; 0.; 1.; 1. |] (Plane.through p q r);
        check 0. [| 0.; 0.; -1.; -1. |] (Plane.through p r q);
        check 0. [| 0.; 0.; 1. |] (Plane.normal (Plane.through p q r)));
    prop "a plane through three points holds them"
      (Gen.triple place place place) (fun (p, q, r) ->
        let n = cross (q -: p) (r -: p) in
        assume (length n > 0.1);
        same 1e-11 (plane p n) (Plane.through (of_v p) (of_v q) (of_v r)));
    test "through one point is NaN" (fun () ->
        let p = tensor [ 1.; 2.; 3. ] in
        nan_all (Plane.through p p p));
    prop "a moved plane is through the moved point"
      (Gen.triple rigid place direction) (fun (m, p, n) ->
        same 1e-12
          (plane (apply m p) (turn m n))
          (Plane.move (motion m) (plane p n)));
    prop "scale is through the scaled point"
      (Gen.triple place direction (Gen.float_range 0.2 5.))
      (fun (p, n, f) ->
        same 1e-13 (plane (f *: p) n) (Plane.scale (plane p n) (scalar f)));
    test "normalize scales the normal to 1" (fun () ->
        check 1e-15 [| 0.; 0.6; 0.8; 2. |]
          (Plane.normalize (tensor [ 0.; 3.; 4.; 10. ]));
        nan_all (Plane.normal (Plane.normalize (tensor [ 0.; 0.; 0.; 1. ]))));
  ]

let distances =
  [
    test "signed_distance is positive on the normal's side" (fun () ->
        let p = plane (0., 0., 2.) z in
        check 0. [| 3. |] (Plane.signed_distance p (tensor [ 7.; 8.; 5. ]));
        check 0. [| -2. |] (Plane.signed_distance p (tensor [ 7.; 8.; 0. ])));
    prop "it is the height over the plane" (Gen.triple place direction place)
      (fun (p, n, x) ->
        check 1e-13
          [| dot (x -: p) (unit n) |]
          (Plane.signed_distance (plane p n) (of_v x)));
  ]

(* Two planes *)

let line_of p q =
  let ~line, ~hit:_ = Plane.meet p q in
  line

let two_planes =
  [
    test "meet runs along the cross product of the normals" (fun () ->
        let p = plane (1., 0., 0.) (1., 0., 0.) in
        let q = plane (0., 2., 0.) (0., 1., 0.) in
        let ~line:l, ~hit = Plane.meet p q in
        is_hit true hit;
        (* Through (1, 2, 0) along z. *)
        check 0. [| 0.; 0.; 1.; 2.; -1.; 0. |] l;
        check 0. [| 0.; 0.; -1.; -2.; 1.; 0. |] (line_of q p));
    prop "it is through a point of both"
      (Gen.quad place direction place direction) (fun (p, n, q, n') ->
        let n = unit n and n' = unit n' in
        let d = cross n n' in
        assume (length d > 0.1);
        (* The point of both nearest to the origin, by a linear system. *)
        let rows = Nx.stack [ of_v n; of_v n'; of_v d ] in
        let heights = tensor [ dot n p; dot n' q; 0. ] in
        let x = floats (Nx.solve rows heights) in
        let ~line:l, ~hit = Plane.meet (plane p n) (plane q n') in
        is_hit true hit;
        same 1e-10 (line (x.(0), x.(1), x.(2)) d) l);
    cases "parallel planes miss"
      ~id:(fun (name, _, _) -> name)
      [
        ("apart", (1., 2., 2.), 4.);
        ("facing", (-1., -2., -2.), 4.);
        ("equal", (1., 2., 2.), 0.);
      ]
      (fun (_, n, height) ->
        let p = plane (0., 0., 0.) (1., 2., 2.)
        and q = plane (height, 0., 0.) n in
        let ~line:l, ~hit = Plane.meet p q in
        is_hit false hit;
        same 1e-14 l (Line.normalize l);
        finite_derivatives "line" line_of p q);
    cases "the greatest sine of parallel planes is 8 epsilons, in float32"
      ~id:string_of_float [ 7.; 8.; 9. ] (fun n ->
        let { Nx.Dtype.epsilon; _ } = Nx.Dtype.float_format Nx.float32 in
        let plane x = Nx.cast Nx.float32 (tensor [ x; 0.; 1.; 2. ]) in
        let ~hit, .. = Plane.meet (plane 0.) (plane (n *. epsilon)) in
        is_hit (n > 8.) hit);
    prop "planes of one normal miss in float32, moved or not"
      (Gen.quad rigid place direction size) (fun (m, p, n, scale) ->
        let single x = Nx.cast Nx.float32 x in
        let make s =
          Plane.make ~point:(single (of_v p)) ~normal:(single (of_v (s *: n)))
        in
        let p = make 1. and q = make scale in
        let ~hit, .. = Plane.meet p q in
        is_hit false hit;
        let m = single (motion m) in
        let ~hit, .. = Plane.meet (Plane.move m p) (Plane.move m q) in
        is_hit ~msg:"moved" false hit);
  ]

(* A plane and a sphere *)

let circle_of p s =
  let ~circle, ~hit:_ = Plane.meet_sphere p s in
  Nx.concatenate ~axis:(-1)
    [
      Circle.center circle;
      Circle.normal circle;
      Nx.unsqueeze ~axes:[ -1 ] (Circle.radius circle);
    ]

let plane_and_sphere =
  [
    test "meet_sphere has the plane's normal" (fun () ->
        let ball = sphere (1., 2., 0.) 5. in
        let ~circle:c, ~hit = Plane.meet_sphere (plane (0., 0., 3.) z) ball in
        is_hit true hit;
        check 1e-14 [| 1.; 2.; 3. |] (Circle.center c);
        check 1e-14 [| 0.; 0.; 1. |] (Circle.normal c);
        check 1e-14 [| 4. |] (Circle.radius c);
        let under = plane (0., 0., 3.) (0., 0., -1.) in
        let ~circle:c, ~hit:_ = Plane.meet_sphere under ball in
        check 1e-14 [| 0.; 0.; -1. |] (Circle.normal c));
    test "a negative multiple of the sphere turns the normal around" (fun () ->
        let ball = sphere (1., 2., 0.) 5. in
        let normal factor =
          let p = plane (0., 0., 3.) z in
          let ~circle, ~hit = Plane.meet_sphere p (Nx.mul_s ball factor) in
          is_hit true hit;
          check 1e-14 [| 4. |] (Circle.radius circle);
          Circle.normal circle
        in
        check 1e-14 [| 0.; 0.; 1. |] (normal 3.);
        check 1e-14 [| 0.; 0.; -1. |] (normal (-1.)));
    prop "it is the circle under the center"
      (Gen.quad place direction place size) (fun (p, n, c, r) ->
        let n = unit n in
        let height = dot n (c -: p) in
        assume (Float.abs (Float.abs height -. r) > 1e-3);
        cover "hit" (Float.abs height < r);
        cover "miss" (Float.abs height > r);
        let ~circle:x, ~hit = Plane.meet_sphere (plane p n) (sphere c r) in
        is_hit (Float.abs height < r) hit;
        if Float.abs height < r then
          let r = Float.sqrt ((r *. r) -. (height *. height)) in
          same 1e-10 (circle (c -: (height *: n)) n r) x);
    cases "misses" ~id:fst
      [
        ("apart", sphere (0., 0., 9.) 2.);
        ("a point beside it", sphere (1., 2., 3.) 0.);
        ("a plane", Sphere.of_plane (plane (1., 0., 0.) (1., 1., 0.)));
        ("a parallel plane", Sphere.of_plane (plane (0., 0., 5.) z));
      ]
      (fun (_, s) ->
        let p = plane (0., 0., 0.) z in
        let ~hit, .. = Plane.meet_sphere p s in
        is_hit false hit;
        finite "circle" (circle_of p s);
        finite_derivatives "circle" circle_of p s);
  ]

let () =
  exit
    (run "hvel plane"
       [
         group "building" building;
         group "signed_distance" distances;
         group "meet" two_planes;
         group "meet_sphere" plane_and_sphere;
       ])
