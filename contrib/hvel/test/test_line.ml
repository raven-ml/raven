(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Windtrap
open Hvel
open Space

let along_z = line (1., 0., 0.) (0., 0., 1.)
(* Building *)

let building =
  [
    test "make" (fun () ->
        check 0.
          [| 0.; 0.; 1.; 0.; -1.; 0. |]
          (Line.make
             ~point:(tensor [ 1.; 0.; 7. ])
             ~direction:(tensor [ 0.; 0.; 2. ])));
    test "through runs from its first point to its second" (fun () ->
        let p = tensor [ 1.; 2.; 3. ] and q = tensor [ 1.; 2.; 5. ] in
        check 0. [| 0.; 0.; 1.; 2.; -1.; 0. |] (Line.through p q);
        check 0. [| 0.; 0.; -1.; -2.; 1.; 0. |] (Line.through q p);
        check 0. [| 0.; 0.; 1. |] (Line.direction (Line.through p q)));
    prop "a line has its direction and its moment" (Gen.pair place direction)
      (fun (p, d) ->
        same 1e-14 (line p d) (Line.make ~point:(of_v p) ~direction:(of_v d)));
    test "through one point is NaN" (fun () ->
        let p = tensor [ 1.; 2.; 3. ] in
        nan_all (Line.through p p));
    prop "a moved line is through the moved points"
      (Gen.triple rigid place direction) (fun (m, p, d) ->
        same 1e-12
          (line (apply m p) (turn m d))
          (Line.move (motion m) (line p d)));
  ]

(* Points *)

(* The point of the line nearest to [x], from a parameter along it. *)
let foot p d x =
  let d = unit d in
  p +: (dot (x -: p) d *: d)

let points =
  [
    test "distance and closest" (fun () ->
        let p = tensor [ 4.; 4.; 9. ] in
        check 0. [| 5. |] (Line.distance along_z p);
        check 0. [| 1.; 0.; 9. |] (Line.closest along_z p));
    prop "they agree with a parameter along the line"
      (Gen.triple place direction place) (fun (p, d, x) ->
        let y = foot p d x in
        check 1e-13 [| length (x -: y) |] (Line.distance (line p d) (of_v x));
        same 1e-13 (of_v y) (Line.closest (line p d) (of_v x)));
    test "the distance from a point of the line has a zero gradient" (fun () ->
        let p = tensor [ 1.; 0.; 5. ] in
        check 0. [| 0. |] (Line.distance along_z p);
        check 0. [| 0.; 0.; 0. |] (Rune.grad' (Line.distance along_z) p);
        check 0. (Array.make 6 0.)
          (Rune.grad' (fun l -> Line.distance l p) along_z));
  ]

(* Two lines *)

let both l k =
  let ~first, ~second = Line.closest_points l k in
  Nx.concatenate ~axis:(-1) [ first; second ]

let gap l k =
  let ~first, ~second = Line.closest_points l k in
  Point.distance first second

let two_lines =
  let x_axis = line (0., 0., 0.) (1., 0., 0.) in
  [
    test "closest_points" (fun () ->
        check 0.
          [| 2.; 0.; 0.; 2.; 0.; 1. |]
          (both x_axis (line (2., 5., 1.) (0., 1., 0.))));
    prop "the points are on their lines, across from each other"
      (Gen.quad place direction place direction) (fun (p, d, q, e) ->
        let c = cross (unit d) (unit e) in
        assume (length c > 0.1);
        let l = line p d and k = line q e in
        let ~first, ~second = Line.closest_points l k in
        check 1e-11 [| 0. |] (Line.distance l first);
        check 1e-11 [| 0. |] (Line.distance k second);
        check 1e-11
          [| Float.abs (dot (q -: p) (unit c)) |]
          (Point.distance first second));
    test "lines that cross meet in a point" (fun () ->
        let l = line (1., 2., 3.) (1., 1., 0.) in
        let k = line (1., 2., 3.) (0., 1., 5.) in
        check 1e-14 [| 1.; 2.; 3.; 1.; 2.; 3. |] (both l k);
        finite_derivatives "crossing" gap l k);
    cases "lines without one nearest pair"
      ~id:(fun (name, _, _) -> name)
      [
        ("parallel", line (4., 0., 3.) (1., 0., 0.), 3.);
        ("opposite", line (4., 4., 3.) (-2., 0., 0.), 5.);
        ("the same line", line (7., 0., 0.) (3., 0., 0.), 0.);
      ]
      (fun (_, k, distance) ->
        check 1e-15 [| distance |] (gap x_axis k);
        let ~first, ~second = Line.closest_points x_axis k in
        check 0. [| 0. |] (Line.distance x_axis first);
        check 0. [| 0. |] (Line.distance k second);
        finite_derivatives "points" both x_axis k;
        finite_derivatives "distance" gap x_axis k);
    cases "lines close to parallel, in float32" ~id:string_of_float
      [ 1e-7; 1e-6; 1e-5; 1e-3 ] (fun angle ->
        let l = Nx.cast Nx.float32 x_axis in
        let k = line (0., 0., 1.) (cos angle, sin angle, 0.) in
        let k = Nx.cast Nx.float32 k in
        check 1e-6 [| 1. |] (gap l k);
        finite_derivatives "points" both l k);
  ]

(* Planes *)

let point_of l p =
  let ~point, ~hit:_ = Line.meet_plane l p in
  point

let planes =
  [
    test "meet_plane" (fun () ->
        let floor = plane (0., 0., 5.) (0., 0., 1.) in
        let ~point, ~hit = Line.meet_plane along_z floor in
        check 0. [| 1.; 0.; 5. |] point;
        is_hit true hit);
    prop "it agrees with a parameter along the line"
      (Gen.quad place direction place direction) (fun (p, d, q, n) ->
        let slope = dot (unit n) (unit d) in
        assume (Float.abs slope > 0.05);
        let t = dot (q -: p) (unit n) /. slope in
        let ~point, ~hit = Line.meet_plane (line p d) (plane q n) in
        same 1e-11 (of_v (p +: (t *: unit d))) point;
        is_hit true hit);
    cases "a parallel line misses"
      ~id:(fun (name, _, _) -> name)
      [
        ("beside the plane", line (1., 2., 3.) (1., 0., 0.), 2.);
        ("in the plane", line (1., 2., 3.) (1., 0., 0.), 3.);
        ("the other way", line (1., 2., 3.) (-1., 4., 0.), 3.);
      ]
      (fun (_, l, height) ->
        let p = plane (0., 0., height) (0., 0., 1.) in
        let ~point, ~hit = Line.meet_plane l p in
        is_hit false hit;
        finite "point" point;
        finite_derivatives "derivative" point_of l p);
    prop "a line drawn in a plane misses in float32"
      (Gen.quad rigid place direction direction) (fun (m, p, d, e) ->
        assume (length (cross (unit d) (unit e)) > 0.1);
        let single v = Nx.cast Nx.float32 (of_v v) in
        let l = Line.make ~point:(single p) ~direction:(single d) in
        let n = Nx.cross (single d) (single e) in
        let p = Plane.make ~point:(single p) ~normal:n in
        let ~hit, .. = Line.meet_plane l p in
        is_hit false hit;
        let m = Nx.cast Nx.float32 (motion m) in
        let ~hit, .. = Line.meet_plane (Line.move m l) (Plane.move m p) in
        is_hit ~msg:"moved" false hit);
    test "a selection by hit has a gradient that is finite" (fun () ->
        let floor = plane (0., 0., 5.) (0., 0., 1.) in
        let lines =
          Nx.stack
            [
              along_z;
              line (0., 0., 1.) (1., 0., 0.);
              line (0., 0., 0.) (0., 3., 4.);
            ]
        in
        let height lines =
          let ~point, ~hit = Line.meet_plane lines floor in
          let hit = Nx.unsqueeze ~axes:[ -1 ] hit in
          Nx.where hit point (Nx.full_like point (-1.))
        in
        check 1e-14 [| 1.; 0.; 5.; -1.; -1.; -1.; 0.; 3.75; 5. |] (height lines);
        let g = Rune.grad' (fun l -> Nx.sum (height l)) lines in
        finite "gradient" g;
        check 0. (Array.make 6 0.) (Nx.get [ 1 ] g));
    cases "the greatest sine of a parallel line is 8 epsilons, in float32"
      ~id:string_of_float [ 7.; 8.; 9.; -8.; -9. ] (fun n ->
        let { Nx.Dtype.epsilon; _ } = Nx.Dtype.float_format Nx.float32 in
        let p = tensor [ n *. epsilon; 0.; 1.; 2. ] in
        let l = line (0., 0., 0.) (1., 0., 0.) in
        let ~hit, .. =
          Line.meet_plane (Nx.cast Nx.float32 l) (Nx.cast Nx.float32 p)
        in
        is_hit (Float.abs n > 8.) hit);
    test "a NaN that decides nothing leaves a miss" (fun () ->
        let l = tensor [ 1.; 0.; 0.; Float.nan; 0.; 0. ] in
        let ~hit, .. = Line.meet_plane l (plane (0., 0., 5.) (0., 0., 1.)) in
        is_hit false hit);
  ]

(* Spheres *)

let ends l s =
  let ~enter, ~leave, ~hit:_ = Line.meet_sphere l s in
  Nx.concatenate ~axis:(-1) [ enter; leave ]

let x_axis = line (0., 0., 0.) (1., 0., 0.)

let misses name l s nearest =
  let ~enter, ~leave, ~hit = Line.meet_sphere l s in
  is_hit ~msg:name false hit;
  check ~msg:"enter" 1e-14 nearest enter;
  check ~msg:"leave" 1e-14 nearest leave;
  finite_derivatives name ends l s

let spheres =
  [
    test "meet_sphere enters and leaves along the line" (fun () ->
        let ball = sphere (5., 0., 0.) 2. in
        let ~enter, ~leave, ~hit = Line.meet_sphere x_axis ball in
        check 0. [| 3.; 0.; 0. |] enter;
        check 0. [| 7.; 0.; 0. |] leave;
        is_hit true hit;
        check 0.
          [| 7.; 0.; 0.; 3.; 0.; 0. |]
          (ends (line (9., 0., 0.) (-1., 0., 0.)) ball));
    prop "it agrees with the roots of a parameter's equation"
      (Gen.quad place direction place size) (fun (p, d, c, r) ->
        (* |p + t d - c|² = r² *)
        let d = unit d and m = p -: c in
        let b = dot m d and k = dot m m -. (r *. r) in
        let discriminant = (b *. b) -. k in
        assume (Float.abs discriminant > 1e-3);
        cover "hit" (discriminant > 0.);
        cover "miss" (discriminant < 0.);
        let ball = sphere c r in
        let ~enter, ~leave, ~hit = Line.meet_sphere (line p d) ball in
        is_hit (discriminant > 0.) hit;
        let half = Float.sqrt (Float.max 0. discriminant) in
        let at t = of_v (p +: (t *: d)) in
        same 1e-10 (at (-.b -. half)) enter;
        same 1e-10 (at (-.b +. half)) leave);
    test "a miss gives the point of the line nearest to the center" (fun () ->
        misses "beside" x_axis (sphere (5., 0., 3.) 2.) [| 5.; 0.; 0. |]);
    test "a tangent" (fun () ->
        (* 3, 4 and 5 make its distance to the center exact. *)
        let l = line (0., 5., 0.) (1., 0., 0.)
        and ball = sphere (0., 0., 0.) 5. in
        let ~enter, ~leave, ~hit = Line.meet_sphere l ball in
        is_hit true hit;
        check 0. [| 0.; 5.; 0. |] enter;
        check 0. [| 0.; 5.; 0. |] leave;
        finite_derivatives "tangent" ends l ball);
    test "a point on the line" (fun () ->
        let p = Sphere.of_point (tensor [ 4.; 0.; 0. ]) in
        check 0. [| 4.; 0.; 0.; 4.; 0.; 0. |] (ends x_axis p);
        finite_derivatives "point" ends x_axis p);
    test "a plane misses" (fun () ->
        let wall = Sphere.of_plane (plane (3., 0., 0.) (1., 0., 0.)) in
        let ~enter, ~leave, ~hit = Line.meet_sphere x_axis wall in
        is_hit false hit;
        finite "enter" enter;
        same 0. enter leave;
        finite_derivatives "plane" ends x_axis wall);
    test "a sphere has any positive scale" (fun () ->
        check 1e-15
          [| 3.; 0.; 0.; 7.; 0.; 0. |]
          (ends x_axis (Nx.mul_s (sphere (5., 0., 0.) 2.) 3.)));
  ]

(* Free numbers *)

let six = Gen.pair direction place

let normalizing =
  [
    test "normalize is the axis of the twist" (fun () ->
        (* It turns by 2 around the line through (1, 0, 0) along z and slides by
           6 along it. *)
        check 0.
          [| 0.; 0.; 1.; 0.; -1.; 0. |]
          (Line.normalize (tensor [ 0.; 0.; 2.; 0.; -2.; 6. ])));
    prop "it restores both equations, and leaves a line" six (fun (w, v) ->
        let l = Line.normalize (tensor (list w @ list v)) in
        let d = Twist.angular l and m = Twist.linear l in
        check 1e-14 [| 1. |] (Nx.vecdot d d);
        check 1e-12 [| 0. |] (Nx.vecdot d m);
        same 1e-12 l (Line.normalize l));
    prop "it commutes with move" (Gen.pair rigid six) (fun (m, (w, v)) ->
        let m = motion m and l = tensor (list w @ list v) in
        same 1e-10
          (Line.move m (Line.normalize l))
          (Line.normalize (Line.move m l)));
    test "it is NaN without a direction" (fun () ->
        nan_all (Line.normalize (tensor [ 0.; 0.; 0.; 1.; 2.; 3. ])));
  ]

(* Rounding *)

(* Median errors in float32 of points about 1 from a place far from the origin.
   A product of two positions whose terms are rounded, in place of a position
   and a difference, gives 2e-4 where a line meets a plane 100 away. *)
let rounding =
  let single x = Nx.cast Nx.float32 x in
  [
    cases "a line meets a plane"
      ~id:(fun (d, _) -> string_of_float d)
      [ (1., 4e-7); (10., 3e-6); (100., 3e-5); (1000., 3e-4) ]
      (fun (distance, than) ->
        let row ~uniform:_ ~direction o =
          let d = direction () in
          let rec normal () =
            let n = direction () in
            if Float.abs (dot n d) > 0.2 then n else normal ()
          in
          [ list o; list (o +: d); list (o +: direction ()); list (normal ()) ]
        in
        match columns [ 3; 3; 3; 3 ] (far_scene 4000 distance row) with
        | [ p; q; a; n ] ->
            let u = Nx.sub q p in
            let t = Nx.div (Nx.vecdot (Nx.sub a p) n) (Nx.vecdot u n) in
            let x = Nx.add p (Nx.mul (Nx.unsqueeze ~axes:[ -1 ] t) u) in
            let ~point, .. =
              Line.meet_plane
                (Line.through (single p) (single q))
                (Plane.make ~point:(single a) ~normal:(single n))
            in
            at_most float_exact ~than (median_error x point)
        | _ -> fail "four columns");
    cases "a line meets a sphere"
      ~id:(fun (d, _) -> string_of_float d)
      [ (1., 1e-6); (10., 2e-5); (100., 2e-3); (1000., 0.15) ]
      (fun (distance, than) ->
        let row ~uniform ~direction o =
          let d = direction () in
          let c = o +: (uniform 0. 0.5 *: direction ()) in
          [ list o; list (o +: d); list c; [ uniform 0.7 1. ] ]
        in
        match columns [ 3; 3; 3; 1 ] (far_scene 4000 distance row) with
        | [ p; q; c; r ] ->
            let r = Nx.squeeze ~axes:[ -1 ] r in
            let d = Nx.sub q p and m = Nx.sub p c in
            let a = Nx.vecdot d d and b = Nx.vecdot m d in
            let k = Nx.sub (Nx.vecdot m m) (Nx.square r) in
            let root = Nx.sqrt (Nx.sub (Nx.square b) (Nx.mul a k)) in
            let t = Nx.div (Nx.neg (Nx.add b root)) a in
            let x = Nx.add p (Nx.mul (Nx.unsqueeze ~axes:[ -1 ] t) d) in
            let ~enter, .. =
              Line.meet_sphere
                (Line.through (single p) (single q))
                (Sphere.make ~center:(single c) ~radius:(single r))
            in
            at_most float_exact ~than (median_error x enter)
        | _ -> fail "four columns");
  ]

let scaling =
  [
    prop "scale matches Line.make on scaled point"
      (Gen.triple place direction (Gen.float_range 0.2 5.))
      (fun (p, d, f) ->
        let l = line p d in
        let expected = Line.make ~point:(of_v (f *: p)) ~direction:(of_v d) in
        same 1e-13 expected (Line.scale l (scalar f)));
  ]

let () =
  exit
    (run "hvel line"
       [
         group "building" building;
         group "points" points;
         group "two lines" two_lines;
         group "meet_plane" planes;
         group "meet_sphere" spheres;
         group "normalize" normalizing;
         group "rounding" rounding;
         group "scaling" scaling;
       ])
