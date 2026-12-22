(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Windtrap
open Hvel
open Space

let suite =
  [
    test "make holds the angular velocity first" (fun () ->
        let angular = tensor [ 1.; 2.; 3. ]
        and linear = tensor [ 4.; 5.; 6. ] in
        let v = Twist.make ~angular ~linear in
        check 0. [| 1.; 2.; 3.; 4.; 5.; 6. |] v;
        check 0. [| 1.; 2.; 3. |] (Twist.angular v);
        check 0. [| 4.; 5.; 6. |] (Twist.linear v));
    test "a wheel that rolls" (fun () ->
        (* Its hub is at (0, 0, 1) and goes along x at speed 2, and it turns by
           2 a second around y. It touches the ground without slipping, and its
           top goes twice as fast as the hub. *)
        let hub = (0., 0., 1.) and u = (2., 0., 0.) and w = (0., 2., 0.) in
        let v =
          Twist.make ~angular:(of_v w) ~linear:(of_v (u +: cross hub w))
        in
        check 0. [| 2.; 0.; 0. |] (Twist.velocity v (of_v hub));
        check 0. [| 0.; 0.; 0. |] (Twist.velocity v (tensor [ 0.; 0.; 0. ]));
        check 0. [| 4.; 0.; 0. |] (Twist.velocity v (tensor [ 0.; 0.; 2. ])));
    prop "velocity is that of a point that follows the twist"
      (Gen.triple direction place place) (fun (w, u, p) ->
        let v = Twist.make ~angular:(of_v w) ~linear:(of_v u) in
        let path t = Point.move (Motion.exp (Nx.mul v t)) (of_v p) in
        let _, velocity = Rune.jvp' path (scalar 0.) (scalar 1.) in
        same 1e-13 velocity (Twist.velocity v (of_v p));
        check 1e-13 (Array.of_list (list (cross w p +: u))) velocity);
    test "a line is the twist that turns around it" (fun () ->
        (* Around the line through (1, 0, 0) along z, the origin goes to -y. *)
        let l = line (1., 0., 0.) (0., 0., 1.) in
        check 0. [| 0.; -1.; 0. |] (Twist.velocity l (tensor [ 0.; 0.; 0. ]));
        check 0. [| 0.; 0.; 0. |] (Twist.velocity l (tensor [ 1.; 0.; 5. ])));
    prop "a moved body has the moved velocities"
      (Gen.quad rigid direction place place) (fun (m, w, u, p) ->
        let v = Twist.make ~angular:(of_v w) ~linear:(of_v u) in
        same 1e-12
          (Vector.move (motion m) (Twist.velocity v (of_v p)))
          (Twist.velocity (Twist.move (motion m) v) (of_v (apply m p))));
    prop "following a moved twist" (Gen.triple rigid direction place)
      (fun (m, w, u) ->
        let m = motion m in
        let v = Twist.make ~angular:(of_v w) ~linear:(of_v u) in
        same 1e-11
          (Motion.chain [ m; Motion.exp v; Motion.inverse m ])
          (Motion.exp (Twist.move m v)));
    prop "a force and its torque move as a twist"
      (Gen.quad rigid (Gen.pair place place) place place)
      (fun (m, (p, q), f, g) ->
        (* The force [f] at [p] and [g] at [q]. *)
        let sum p f q g =
          tensor (list (f +: g) @ list (cross p f +: cross q g))
        in
        same 1e-12
          (sum (apply m p) (turn m f) (apply m q) (turn m g))
          (Twist.move (motion m) (sum p f q g)));
  ]

let () = exit (run "hvel twist" [ group "twists" suite ])
