(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Windtrap
open Hvel
open Space

let single x = Nx.cast Nx.float32 x
let o = (0., 0., 0.)

(* Building *)

let building =
  [
    test "make" (fun () ->
        let center = tensor [ 1.; 2.; 2. ] in
        let s = Sphere.make ~center ~radius:(scalar 1.) in
        check 0. [| 1.; 2.; 2.; 4.; 1. |] s;
        same 0. s (Sphere.make ~center ~radius:(scalar (-1.))));
    test "of_point and of_plane" (fun () ->
        check 0. [| 1.; 2.; 2.; 4.5; 1. |]
          (Sphere.of_point (tensor [ 1.; 2.; 2. ]));
        check 0. [| 0.; 0.; -1.; -5.; 0. |]
          (Sphere.of_plane (tensor [ 0.; 0.; 1.; 5. ])));
    prop "center and radius read what make was given, at any scale"
      (Gen.triple place size size) (fun (c, r, scale) ->
        let s = Nx.mul_s (sphere c r) scale in
        same 1e-13 (of_v c) (Sphere.center s);
        check 1e-11 [| r |] (Sphere.radius s));
    test "through" (fun () ->
        let p x y z = tensor [ x; y; z ] in
        check 0. [| 0.; 0.; 0.; -0.5; 1. |]
          (Sphere.through (p 1. 0. 0.) (p (-1.) 0. 0.) (p 0. 1. 0.) (p 0. 0. 1.)));
    prop "a sphere through four points holds them"
      (Gen.quad place place place place) (fun (p, q, r, s) ->
        assume (Float.abs (dot (cross (q -: p) (r -: p)) (s -: p)) > 0.5);
        let t = Sphere.through (of_v p) (of_v q) (of_v r) (of_v s) in
        List.iter
          (fun x -> check 1e-9 [| 0. |] (Sphere.signed_distance t (of_v x)))
          [ p; q; r; s ]);
    prop "a moved sphere is around the moved center"
      (Gen.triple rigid place size) (fun (m, c, r) ->
        same 1e-11 (sphere (apply m c) r) (Sphere.move (motion m) (sphere c r)));
    test "a plane has no finite center" (fun () ->
        let s = Sphere.of_plane (tensor [ 0.; 0.; 1.; 5. ]) in
        equal bool false
          (Array.for_all Float.is_finite (floats (Sphere.center s)));
        equal float_exact infinity (Nx.item [] (Sphere.radius s)));
    test "numbers that no point satisfies have the radius 0" (fun () ->
        (* The mean of two points 2 apart. *)
        let a = Sphere.of_point (tensor [ 1.; 0.; 0. ]) in
        let b = Sphere.of_point (tensor [ -1.; 0.; 0. ]) in
        let mean = Nx.mul_s (Nx.add a b) 0.5 in
        check 0. [| 0.; 0.; 0. |] (Sphere.center mean);
        check 0. [| 0. |] (Sphere.radius mean);
        check 0. [| -1. |] (Sphere.inner_product mean mean);
        check 0. (Array.make 5 0.) (Rune.grad' Sphere.radius mean));
    prop "a mean of spheres"
      (Gen.pair (Gen.pair place size) (Gen.pair place size))
      (fun ((c, r), (d, q)) ->
        (* Its squared radius is the mean of the squared radii less the centers'
           mean squared distance to their mean. *)
        let mean = Nx.mul_s (Nx.add (sphere c r) (sphere d q)) 0.5 in
        same 1e-14 (of_v (0.5 *: (c +: d))) (Sphere.center mean);
        let apart = 0.5 *: (c -: d) in
        check 1e-13
          [| (((r *. r) +. (q *. q)) /. 2.) -. dot apart apart |]
          (Sphere.inner_product mean mean));
  ]

(* Distances *)

let distances =
  [
    test "signed_distance is negative inside" (fun () ->
        let s = sphere (1., 0., 0.) 2. in
        check 0. [| 3. |] (Sphere.signed_distance s (tensor [ 6.; 0.; 0. ]));
        check 0. [| -2. |] (Sphere.signed_distance s (tensor [ 1.; 0.; 0. ]));
        check 0. [| 0. |] (Sphere.signed_distance s (tensor [ 1.; 2.; 0. ])));
    prop "it is the distance to the center less the radius, at any scale"
      (Gen.quad place size place size) (fun (c, r, x, scale) ->
        let s = Nx.mul_s (sphere c r) scale in
        check 1e-12
          [| length (x -: c) -. r |]
          (Sphere.signed_distance s (of_v x)));
    prop "of a point it is the distance" (Gen.pair place place) (fun (c, x) ->
        (* The radius of a point is the root of a rounding. *)
        let p = Sphere.of_point (of_v c) in
        check 1e-6 [| length (x -: c) |] (Sphere.signed_distance p (of_v x)));
    prop "of a plane it is the plane's" (Gen.triple place direction place)
      (fun (p, n, x) ->
        let p = plane p n and x = of_v x in
        same 1e-13
          (Plane.signed_distance p x)
          (Sphere.signed_distance (Sphere.of_plane p) x));
    test "one call measures a set that mixes them" (fun () ->
        let scene =
          Nx.stack
            [
              Sphere.of_point (tensor [ 0.; 0.; 1. ]);
              sphere (0., 0., 9.) 2.;
              Sphere.of_plane (plane (0., 0., 1.) (0., 0., 1.));
            ]
        in
        let x = tensor [ 0.; 0.; 5. ] in
        check 1e-15 [| 4.; 2.; 4. |] (Sphere.signed_distance scene x);
        finite "gradient"
          (Rune.jacrev' (fun s -> Sphere.signed_distance s x) scene);
        check 1e-15
          [| 0.; 0.; 1.; 0.; 0.; -1.; 0.; 0.; 1. |]
          (Rune.jacrev' (Sphere.signed_distance scene) x));
    test "a negative multiple exchanges inside and outside" (fun () ->
        let s = sphere (1., 0., 0.) 2. in
        let x = tensor [ 6.; 0.; 0. ] and t = sphere (0., 1., 0.) 1. in
        let opposite = Nx.mul_s s (-3.) in
        check 1e-15 [| -3. |] (Sphere.signed_distance opposite x);
        same 1e-14
          (Nx.mul_s (Sphere.inner_product s t) (-3.))
          (Sphere.inner_product opposite t);
        same 0. (Sphere.radius s) (Sphere.radius opposite));
    test "a point measured from itself" (fun () ->
        let p = tensor [ 0.1; 0.2; 0.3 ] in
        let s = Sphere.of_point p in
        check 0. [| 0. |] (Sphere.signed_distance s p);
        check 0. [| 0.; 0.; 0. |] (Rune.grad' (Sphere.signed_distance s) p);
        finite "by the sphere"
          (Rune.grad' (fun s -> Sphere.signed_distance s p) s));
    cases "spheres that are nearly planes, in float32" ~id:string_of_float
      [ 1e2; 1e4; 1e6; 1e8 ] (fun r ->
        (* The sphere of radius [r] under the origin, at the scale of a
           plane. *)
        let s = single (tensor [ 0.; 0.; -1.; 0.; 1. /. r ]) in
        let at x h = Sphere.signed_distance s (single (tensor [ x; 0.; h ])) in
        check 1e-6 [| 2. |] (at 0. 2.);
        check 1e-6 [| -2. |] (at 0. (-2.));
        check 1e-6
          [| 2. +. (9. /. (Float.hypot 3. (r +. 2.) +. r +. 2.)) |]
          (at 3. 2.));
    test "a point far from the origin keeps small distances in float32"
      (fun () ->
        let p = Sphere.of_point (single (tensor [ 100.; 100.; 100. ])) in
        let x = single (tensor [ 100.; 100.; 100.0625 ]) in
        check 0. [| 0.0625 |] (Sphere.signed_distance p x));
  ]

(* The inner product, by the rows of its doc *)

let products =
  [
    prop "two spheres" (Gen.quad place size place size) (fun (c, r, d, q) ->
        let gap = c -: d in
        check 1e-12
          [| ((r *. r) +. (q *. q) -. dot gap gap) /. 2. |]
          (Sphere.inner_product (sphere c r) (sphere d q));
        check 1e-12
          [| r *. r |]
          (Sphere.inner_product (sphere c r) (sphere c r)));
    prop "points" (Gen.triple place place size) (fun (p, q, r) ->
        let gap = p -: q in
        let point p = Sphere.of_point (of_v p) in
        check 1e-13
          [| -.dot gap gap /. 2. |]
          (Sphere.inner_product (point p) (point q));
        check 1e-12
          [| ((r *. r) -. dot gap gap) /. 2. |]
          (Sphere.inner_product (point p) (sphere q r)));
    prop "planes" (Gen.quad place direction place direction)
      (fun (p, n, q, n') ->
        let wall p n = Sphere.of_plane (plane p n) in
        check 1e-14
          [| dot (unit n) (unit n') |]
          (Sphere.inner_product (wall p n) (wall q n'));
        check 1e-12
          [| -.dot (unit n) (q -: p) |]
          (Sphere.inner_product (wall p n) (sphere q 2.)));
  ]

(* Meetings *)

let circle_of s t =
  let ~circle, ~hit:_ = Sphere.meet s t in
  Nx.concatenate ~axis:(-1)
    [
      Circle.center circle;
      Circle.normal circle;
      Nx.unsqueeze ~axes:[ -1 ] (Circle.radius circle);
    ]

let meetings =
  [
    prop "a negative multiple of one sphere turns the normal, moved or not"
      (Gen.quad rigid (Gen.pair place place)
         (Gen.pair (Gen.float_range 0.5 1.) (Gen.float_range 0.5 1.))
         (Gen.pair Gen.bool Gen.bool))
      (fun (m, (c, d), (a, b), (s_negative, t_negative)) ->
        assume (length (c -: d) > 0.5);
        cover "one is negative" (s_negative <> t_negative);
        cover "both are" (s_negative && t_negative);
        (* Each holds the point halfway between the centers. *)
        let r = length (c -: d) in
        let signed x negative = if negative then -.x else x in
        let a = signed a s_negative and b = signed b t_negative in
        let normal f =
          let s = Nx.mul_s (sphere (f c) r) a in
          let t = Nx.mul_s (sphere (f d) r) b in
          let ~circle, ~hit = Sphere.meet s t in
          is_hit true hit;
          Circle.normal circle
        in
        let n = Float.copy_sign 1. (a *. b) *: unit (c -: d) in
        same ~msg:"in place" 1e-10 (of_v n) (normal Fun.id);
        same ~msg:"moved" 1e-10 (of_v (turn m n)) (normal (apply m)));
    test "the normal points from the second center to the first" (fun () ->
        let s = sphere o 5. and t = sphere (6., 0., 0.) 5. in
        let ~hit, .. = Sphere.meet s t in
        is_hit true hit;
        check 1e-14 [| 3.; 0.; 0.; -1.; 0.; 0.; 4. |] (circle_of s t);
        check 1e-14 [| 3.; 0.; 0.; 1.; 0.; 0.; 4. |] (circle_of t s);
        check 1e-14
          [| 3.; 0.; 0.; -1.; 0.; 0.; 4. |]
          (circle_of (Nx.mul_s s 2.) (Nx.mul_s t 7.)));
    prop "the circle of two spheres" (Gen.quad place size place size)
      (fun (c, r, d, q) ->
        let n = c -: d in
        let gap = length n in
        assume (gap > 0.1);
        (* From [d] along the normal, by the law of cosines. *)
        let along = ((gap *. gap) +. (q *. q) -. (r *. r)) /. (2. *. gap) in
        let square = (q *. q) -. (along *. along) in
        assume (Float.abs square > 1e-3);
        cover "hit" (square > 0.);
        cover "miss" (square < 0.);
        let ~circle:x, ~hit = Sphere.meet (sphere c r) (sphere d q) in
        is_hit (square > 0.) hit;
        if square > 0. then
          same 1e-9 (circle (d +: (along *: unit n)) n (Float.sqrt square)) x);
    test "a plane among the spheres" (fun () ->
        let wall = Sphere.of_plane (plane (3., 0., 0.) (1., 0., 0.)) in
        let ball = sphere o 5. in
        (* The plane's center is on the side its normal points away from. *)
        check 1e-14 [| 3.; 0.; 0.; 1.; 0.; 0.; 4. |] (circle_of ball wall);
        check 1e-14 [| 3.; 0.; 0.; -1.; 0.; 0.; 4. |] (circle_of wall ball));
    cases "misses"
      ~id:(fun (name, _, _) -> name)
      [
        ("concentric", sphere (1., 2., 3.) 1., sphere (1., 2., 3.) 2.);
        ("equal", sphere (1., 2., 3.) 1., sphere (1., 2., 3.) 1.);
        ( "equal, at two scales",
          Nx.mul_s (sphere (1.1, 2.3, 3.7) 1.) 0.3,
          Nx.mul_s (sphere (1.1, 2.3, 3.7) 1.) 7.1 );
        ("apart", sphere o 1., sphere (3., 0., 0.) 1.);
        ("one inside the other", sphere o 5., sphere (1., 0., 0.) 1.);
        ("two points", sphere o 0., sphere (1., 0., 0.) 0.);
        ("one point", sphere (1., 2., 3.) 0., sphere (1., 2., 3.) 0.);
        ( "crossing planes",
          Sphere.of_plane (plane o (1., 0., 0.)),
          Sphere.of_plane (plane o (0., 1., 0.)) );
        ( "parallel planes",
          Sphere.of_plane (plane o (1., 0., 0.)),
          Sphere.of_plane (plane (1., 0., 0.) (1., 0., 0.)) );
      ]
      (fun (_, s, t) ->
        let ~hit, .. = Sphere.meet s t in
        is_hit false hit;
        finite "circle" (circle_of s t);
        finite_derivatives "circle" circle_of s t);
    test "spheres that touch" (fun () ->
        let s = sphere o 1. and t = sphere (2., 0., 0.) 1. in
        check 1e-14 [| 1.; 0.; 0.; -1.; 0.; 0.; 0. |] (circle_of s t);
        finite_derivatives "circle" circle_of s t);
  ]

(* Rounding *)

let ball center radius =
  Sphere.make ~center:(single center) ~radius:(single radius)

(* A point as a sphere, moved and measured in float32 from a place 1 away. *)
let rounding =
  [
    cases "a moved point"
      ~id:(fun (d, _) -> string_of_float d)
      [ (1., 1e-3); (10., 1e-2); (100., 0.1) ]
      (fun (distance, than) ->
        let row ~uniform ~direction o =
          [
            list o;
            list (uniform 0. 3. *: direction ());
            list (distance *: direction ());
            list (direction ());
          ]
        in
        match columns [ 3; 6; 3 ] (far_scene 4000 distance row) with
        | [ p; twist; away ] ->
            let p = single p and m = Motion.exp (single twist) in
            let x = Nx.add (Point.move m p) (single away) in
            let s = Sphere.move m (Sphere.of_point p) in
            let measured = Sphere.signed_distance s x in
            finite "distances" measured;
            at_most float_exact ~than
              (median_error (Nx.ones_like measured) measured)
        | _ -> fail "three columns");
    far "the numbers of a sphere" (fun d s ->
        let x = ball s.center s.radius and y = ball s.beside s.other in
        let gap = Nx.sub s.center s.beside in
        let square = Nx.vecdot gap gap in
        close ~msg:"center" 1. (Sphere.center x) s.center;
        close ~msg:"radius" (d *. d /. 2.) (Sphere.radius x) s.radius;
        close ~msg:"signed distance" (d *. d)
          (Sphere.signed_distance x (single s.beside))
          (Nx.sub (Nx.sqrt square) s.radius);
        let radii = Nx.add (Nx.square s.radius) (Nx.square s.other) in
        close ~msg:"inner product" (d *. d) (Sphere.inner_product x y)
          (Nx.div_s (Nx.sub radii square) 2.));
    far "a moved sphere" (fun d s ->
        let m = motion { axis = (1., -2., 3.); angle = 2.; shift = o } in
        let x = Sphere.move (single m) (ball s.center s.radius) in
        close ~msg:"center" (3. *. d) (Sphere.center x) (Point.move m s.center);
        close ~msg:"radius" (d *. d) (Sphere.radius x) s.radius);
    far "reading a surface" (fun d s ->
        let x = ball s.center s.radius in
        let column a = Nx.unsqueeze ~axes:[ -1 ] a in
        let out = Nx.sub s.apart s.center in
        let out = Nx.div out (column (Vector.length out)) in
        let p = single s.apart in
        close ~msg:"curvature" (d *. d) (Sphere.curvature x) (Nx.recip s.radius);
        close ~msg:"normal" d (Sphere.normal_at x p) out;
        close ~msg:"closest" (d *. d) (Sphere.closest x p)
          (Nx.add s.center (Nx.mul (column s.radius) out)));
    far "making a surface" (fun d s ->
        let round x =
          close ~msg:"center" (4. *. d) (Sphere.center x) s.center;
          close ~msg:"radius" (2. *. d *. d) (Sphere.radius x) s.radius
        in
        let x = ball s.center s.radius in
        round (Sphere.normalize x);
        let column a = Nx.unsqueeze ~axes:[ -1 ] a in
        let step = Nx.mul (column s.radius) s.normal in
        round
          (Sphere.of_surface
             ~point:(single (Nx.add s.center step))
             ~normal:(single s.normal)
             ~curvature:(single (Nx.recip s.radius)));
        let scaled = Sphere.scale x (single (scalar 3.)) in
        close ~msg:"scaled center" (6. *. d) (Sphere.center scaled)
          (Nx.mul_s s.center 3.);
        close ~msg:"scaled radius"
          (3. *. d *. d)
          (Sphere.radius scaled) (Nx.mul_s s.radius 3.);
        let twist = tensor [ 0.3; -0.2; 0.5; 1.; 2.; -1. ] in
        (* The center moves, and the radius does not. *)
        let rate = Twist.rate_sphere (single twist) x in
        close ~msg:"rate of the center" (4. *. d)
          (Nx.slice [ Nx.A; Nx.R (0, 3) ] rate)
          (Twist.velocity twist s.center));
    far "a sphere through four points" (fun d s ->
        let n = s.normal and m = (crossing s).normal in
        let at v =
          let step = Nx.mul (Nx.unsqueeze ~axes:[ -1 ] s.radius) v in
          single (Nx.add s.center step)
        in
        let up = Vector.length (Nx.cross n m) in
        let up = Nx.div (Nx.cross n m) (Nx.unsqueeze ~axes:[ -1 ] up) in
        let x = Sphere.through (at n) (at (Nx.neg n)) (at m) (at up) in
        close ~msg:"center" d (Sphere.center x) s.center;
        close ~msg:"radius" (d *. d /. 2.) (Sphere.radius x) s.radius);
  ]

(* At the ends of float32's range *)

let one_sphere =
  let read name f =
    corners name (fun ~size ~factor ->
        let s = sphere (size *: (0.1, 0.2, -0.3)) (0.8 *. size) in
        let sizes = tensor [ size; size; size; size *. size; 1. ] in
        let beside = tensor [ size; 0.; 2. *. size ] in
        holds_in_float32 name (f beside) ~sizes:(Nx.mul_s sizes factor)
          (Nx.mul_s s factor))
  in
  let at p x = Nx.cast (Nx.dtype x) p in
  [
    read "normalize" (fun _ -> { f = Sphere.normalize });
    read "curvature" (fun _ -> { f = Sphere.curvature });
    read "normal_at" (fun p -> { f = (fun s -> Sphere.normal_at s (at p s)) });
    read "closest" (fun p -> { f = (fun s -> Sphere.closest s (at p s)) });
  ]

(* The circle where two spheres of one size cross, by the ten numbers of both,
   each at its own factor. *)
let range =
  let numbers size = tensor [ size; size; size; size *. size; 1. ] in
  let read part { f } =
    corners ("the circle's " ^ part) (fun ~size ~factor ->
        let ball c r k = Nx.mul_s (sphere (size *: c) (size *. r)) k in
        let spheres k =
          Nx.concatenate ~axis:0
            [ ball (0.1, 0.2, 0.) 1. factor; ball (0.9, 0.3, 0.4) 0.8 k ]
        in
        let sizes k =
          Nx.concatenate ~axis:0
            [ Nx.mul_s (numbers size) factor; Nx.mul_s (numbers size) k ]
        in
        let meet x =
          Sphere.meet (Nx.slice [ Nx.R (0, 5) ] x) (Nx.slice [ Nx.R (5, 10) ] x)
        in
        let f x =
          let ~circle, ~hit:_ = meet x in
          f circle
        in
        List.iter
          (fun k ->
            let msg = Printf.sprintf "with a factor of %g" k in
            let ~hit, .. = meet (single (spheres k)) in
            is_hit ~msg true hit;
            holds_in_float32 msg { f } ~sizes:(sizes k) (spheres k))
          [ factor; 1. /. factor ])
  in
  [
    read "center" { f = Circle.center };
    read "normal" { f = Circle.normal };
    read "radius" { f = Circle.radius };
  ]

(* Surfaces *)

let up = (0., 0., 1.)

let surfaces =
  [
    test "of_surface matches convex, flat and concave geometry" (fun () ->
        let p = tensor [ 1.; 2.; 3. ] and n = tensor [ 0.; 0.; 2. ] in
        let flat =
          Sphere.of_surface ~point:p ~normal:n ~curvature:(scalar 0.)
        in
        same 1e-15 (Sphere.of_plane (Plane.make ~point:p ~normal:n)) flat;
        check 1e-15 [| 1. |] (Sphere.inner_product flat flat);
        check 1e-15 [| 0. |] (Sphere.curvature flat);
        check 1e-15 [| 0.5 |]
          (Sphere.signed_distance flat (tensor [ 1.; 2.; 3.5 ]));
        let convex =
          Sphere.of_surface ~point:p ~normal:n ~curvature:(scalar 0.5)
        in
        check 1e-15 [| 1. |] (Sphere.inner_product convex convex);
        check 1e-15 [| 0.5 |] (Sphere.curvature convex);
        check 1e-15 [| 1.; 2.; 1. |] (Sphere.center convex);
        check 1e-15 [| 2. |] (Sphere.radius convex);
        check 1e-15 [| 0.25 |]
          (Sphere.signed_distance convex (tensor [ 1.; 2.; 3.25 ]));
        check 1e-15 [| -0.25 |]
          (Sphere.signed_distance convex (tensor [ 1.; 2.; 2.75 ]));
        let concave =
          Sphere.of_surface ~point:p ~normal:n ~curvature:(scalar (-0.5))
        in
        check 1e-15 [| 1. |] (Sphere.inner_product concave concave);
        check 1e-15 [| -0.5 |] (Sphere.curvature concave);
        check 1e-15 [| 1.; 2.; 5. |] (Sphere.center concave);
        check 1e-15 [| 2. |] (Sphere.radius concave);
        check 1e-15 [| 0.25 |]
          (Sphere.signed_distance concave (tensor [ 1.; 2.; 3.25 ]));
        check 1e-15 [| -0.25 |]
          (Sphere.signed_distance concave (tensor [ 1.; 2.; 2.75 ])));
    prop "of_surface, curvature and normal_at agree"
      (Gen.triple place direction (Gen.float_range (-2.) 2.))
      (fun (p, n, kap) ->
        let s =
          Sphere.of_surface ~point:(of_v p) ~normal:(of_v n)
            ~curvature:(scalar kap)
        in
        check 1e-12 [| 1. |] (Sphere.inner_product s s);
        check 1e-12 [| kap |] (Sphere.curvature s);
        check 1e-12 [| 0. |] (Sphere.signed_distance s (of_v p));
        same 1e-12 (of_v (unit n)) (Sphere.normal_at s (of_v p)));
    test "a point has the curvature 0, and a zero gradient" (fun () ->
        let p = Sphere.of_point (tensor [ 1.; -2.; 3. ]) in
        check 0. [| 0. |] (Sphere.curvature p);
        check 0. (Array.make 5 0.) (Rune.grad' Sphere.curvature p));
    prop "closest is along the line to the center, at any scale"
      (Gen.quad place size place size) (fun (c, r, x, scale) ->
        assume (length (x -: c) > 0.1);
        let s = Nx.mul_s (sphere c r) scale in
        let expected = of_v (c +: (r *: unit (x -: c))) in
        same 1e-11 expected (Sphere.closest s (of_v x));
        same 1e-11 expected (Sphere.closest (Nx.neg s) (of_v x)));
    prop "closest on a plane is the foot of the normal"
      (Gen.triple place direction place) (fun (p, n, x) ->
        let height = dot (unit n) (x -: p) in
        same 1e-12
          (of_v (x -: (height *: unit n)))
          (Sphere.closest (Sphere.of_plane (plane p n)) (of_v x)));
    prop "closest is the center of a point, and of five numbers without points"
      (Gen.triple place size place) (fun (c, r, x) ->
        same 1e-6 (of_v c) (Sphere.closest (Sphere.of_point (of_v c)) (of_v x));
        let none = Nx.add (sphere c 0.) (tensor [ 0.; 0.; 0.; r; 0. ]) in
        same 1e-13 (of_v c) (Sphere.closest none (of_v x)));
    test "from the center" (fun () ->
        let c = (1., 2., 3.) in
        let s = sphere c 2. and x = of_v c in
        same 0. (of_v up) (Sphere.normal_at s x);
        same 0. (of_v up) (Sphere.normal_at (Nx.neg s) x);
        check 0. [| 1.; 2.; 5. |] (Sphere.closest s x);
        check 0. [| 1.; 2.; 1. |] (Sphere.closest (Nx.neg s) x);
        finite_derivatives "normal_at" Sphere.normal_at s x;
        finite_derivatives "closest" Sphere.closest s x);
    prop "normalize scales the inner product to 1 and commutes with move"
      (Gen.quad rigid place size size) (fun (m, c, r, scale) ->
        let s = Nx.mul_s (sphere c r) scale and m = motion m in
        let one = Sphere.normalize s in
        check 1e-10 [| 1. |] (Sphere.inner_product one one);
        same 1e-10 (Nx.mul_s (sphere c r) (1. /. r)) one;
        same 1e-9 (Sphere.move m one) (Sphere.normalize (Sphere.move m s)));
    prop "normalize keeps a plane and a surface"
      (Gen.triple place direction (Gen.float_range (-2.) 2.))
      (fun (p, n, kap) ->
        let wall = Sphere.of_plane (plane p n) in
        same 1e-14 wall (Sphere.normalize wall);
        let s =
          Sphere.of_surface ~point:(of_v p) ~normal:(of_v n)
            ~curvature:(scalar kap)
        in
        same 1e-12 s (Sphere.normalize s));
    test "normalize is not finite where no sphere is" (fun () ->
        (* The mean of two points 2 apart. *)
        nan_all (Sphere.normalize (tensor [ 0.; 0.; 0.; 0.5; 1. ]));
        nan_all (Sphere.normalize (tensor [ 0.; 0.; 0.; 0.; 0. ]));
        let p = Sphere.normalize (Sphere.of_point (tensor [ 1.; -2.; 3. ])) in
        equal bool false (Array.exists Float.is_finite (floats p)));
    prop "scale is the sphere of the scaled center and radius"
      (Gen.quad place size place (Gen.float_range 0.2 5.))
      (fun (c, r, d, f) ->
        let s = sphere c r and t = sphere d r and factor = scalar f in
        let scaled = Sphere.scale s factor in
        same 1e-11 (sphere (f *: c) (f *. r)) (Nx.mul_s scaled f);
        same 1e-11 (Sphere.inner_product s t)
          (Sphere.inner_product scaled (Sphere.scale t factor)));
    prop "scale of a plane is Plane.scale's"
      (Gen.triple place direction (Gen.float_range 0.2 5.))
      (fun (p, n, f) ->
        let p = plane p n and factor = scalar f in
        same 1e-14
          (Sphere.of_plane (Plane.scale p factor))
          (Sphere.scale (Sphere.of_plane p) factor));
  ]

let () =
  exit
    (run "hvel sphere"
       [
         group "building" building;
         group "signed_distance" distances;
         group "inner_product" products;
         group "meet" meetings;
         group "rounding" rounding;
         group "range of float32" (one_sphere @ range);
         group "surfaces" surfaces;
       ])
