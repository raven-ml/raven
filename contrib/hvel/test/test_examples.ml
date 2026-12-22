(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Programs a user would write, each with the numbers it must give. *)

open Windtrap
open Hvel

(* The programs *)

let carried world_of_camera points = Point.move world_of_camera points

let tool_pose world_of_base base_of_arm arm_of_tool step =
  let world_of_tool =
    Motion.chain [ world_of_base; base_of_arm; arm_of_tool ]
  in
  let stepped_in_tool = Motion.chain [ world_of_tool; step ] in
  let stepped_in_world = Motion.chain [ step; world_of_tool ] in
  (stepped_in_tool, stepped_in_world)

(* The first point of a ball that a ray from [start] meets. From inside the ball
   it is the point where the ray leaves. *)
let ray_meets ~start ~direction ball =
  let ray = Line.make ~point:start ~direction in
  let ~enter, ~leave, ~hit = Line.meet_sphere ray ball in
  let ahead p = Nx.greater_s (Nx.vecdot (Nx.sub p start) direction) 0. in
  let outside = Nx.unsqueeze ~axes:[ -1 ] (ahead enter) in
  ( ~point:(Nx.where outside enter leave),
    ~hit:(Nx.logical_and hit (ahead leave)) )

let mean_height a b ~center ~radius =
  let ball = Sphere.make ~center ~radius in
  let ~point, ~hit = ray_meets ~start:a ~direction:(Nx.sub b a) ball in
  let z = Nx.slice [ Nx.A; Nx.I 2 ] point in
  let count = Nx.sum (Nx.cast Nx.float32 hit) in
  Nx.div (Nx.sum (Nx.where hit z (Nx.zeros_like z))) (Nx.maximum_s count 1.)

let tool ~axes ~home angles =
  let joint i =
    Motion.around (Nx.get [ i ] axes) ~angle:(Nx.get [ i ] angles)
  in
  Motion.chain (List.init (Nx.dim 0 axes) joint @ [ home ])

let reach gap ~axes ~home ~marks angles =
  Nx.mean (Nx.square (gap (Point.move (tool ~axes ~home angles) marks)))

let gradient ~axes ~home ~marks rail =
  Rune.jit' (Rune.grad' (reach (Line.distance rail) ~axes ~home ~marks))

let losses ~axes ~home ~marks ~goal ~rail ~table q =
  let loss gap = reach gap ~axes ~home ~marks q in
  [
    loss (Point.distance goal);
    loss (Line.distance rail);
    loss (Plane.signed_distance table);
  ]

type 'd state = {
  world_of_tool : (Nx.float32_elt, 'd) motion;
  rail : (Nx.float32_elt, 'd) line;
}

let seen s = Line.move (Motion.inverse s.world_of_tool) s.rail

let step _key s twist =
  let step = Motion.exp (Nx.mul_s twist 0.02) in
  let world_of_tool =
    Motion.normalize (Motion.chain [ s.world_of_tool; step ])
  in
  let s = { s with world_of_tool } in
  let gap = Line.distance s.rail (Motion.translation world_of_tool) in
  ( ~state:s,
    ~observation:(seen s),
    ~reward:(Nx.neg gap),
    ~terminated:(Nx.less_s gap 0.001) )

let scene ~corners ~walls ~balls =
  Nx.concatenate ~axis:0
    [ Sphere.of_point corners; Sphere.of_plane walls; balls ]

let gaps scene points =
  Sphere.signed_distance scene (Nx.unsqueeze ~axes:[ 1 ] points)

let logits queries scene =
  Sphere.inner_product (Nx.unsqueeze ~axes:[ 1 ] queries) scene

let mirror plane line =
  Algebra.(to_line (-sandwich (of_plane plane) (of_line line)))

let move_by_both a b l =
  Algebra.(to_line (sandwich (of_motion a * of_motion b) (of_line l)))

let fit marks targets raw =
  Nx.mean
    (Nx.square
       (Line.distance targets (Point.move (Motion.normalize raw) marks)))

(* A camera's residuals: [cameras] are [world_of_camera], and row [i] of
   [pixels] sees point [point.(i)] from camera [camera.(i)]. *)
let residuals ~cameras ~points ~camera ~point ~focal ~pixels =
  let world_of_camera = Nx.take ~axis:0 camera cameras in
  let p = Nx.take ~axis:0 point points in
  let p = Point.move (Motion.inverse world_of_camera) p in
  let xy = Nx.slice [ Nx.A; Nx.R (0, 2) ] p in
  let z = Nx.slice [ Nx.A; Nx.R (2, 3) ] p in
  Nx.sub (Nx.mul_s (Nx.div xy z) focal) pixels

let retract cameras steps = Motion.chain [ cameras; Motion.exp steps ]

(* A point seen by two cameras, half way between their rays, and how far apart
   the rays pass. *)
let triangulate a b =
  let ~first, ~second = Line.closest_points a b in
  (Nx.mul_s (Nx.add first second) 0.5, Point.distance first second)

(* The first ball each ray meets, how far along the ray, and its normal. *)
let first_hit ~eye ~pixels ~balls =
  let along = Line.direction (Line.through eye pixels) in
  let along = Nx.unsqueeze ~axes:[ 1 ] along in
  let ~point, ~hit = ray_meets ~start:eye ~direction:along balls in
  let t = Nx.vecdot (Nx.sub point eye) along in
  let t = Nx.where hit t (Nx.full_like t Float.infinity) in
  let ball = Nx.argmin ~axis:1 t in
  let center = Nx.take ~axis:0 ball (Sphere.center balls) in
  let point =
    Nx.take_along_axis ~axis:1 (Nx.unsqueeze ~axes:[ 1; 2 ] ball) point
  in
  let point = Nx.squeeze ~axes:[ 1 ] point in
  (Nx.any ~axes:[ 1 ] hit, point, Line.direction (Line.through center point))

(* Where a tilted wheel comes nearest the ground, the gap there, and the
   velocity of the rim. [axle] is the wheel's axis in the hub's frame. *)
let contact ~world_of_hub ~twist_of_hub ~axle ~radius ~ground =
  let hub = Motion.translation world_of_hub in
  let wheel = Plane.make ~point:hub ~normal:(Vector.move world_of_hub axle) in
  let ~line:track, ~hit = Plane.meet wheel ground in
  let down = Line.direction (Line.through hub (Line.closest track hub)) in
  let rim = Nx.add hub (Nx.mul (Nx.unsqueeze ~axes:[ -1 ] radius) down) in
  let slip = Twist.velocity (Twist.move world_of_hub twist_of_hub) rim in
  (rim, Plane.signed_distance ground rim, slip, hit)

(* Arms as tensors, [axes] of shape [n; 6] and [angles] of shape [...; n]. *)
let tips ~axes ~home angles =
  let joints = Motion.around axes ~angle:angles in
  let joints = Nx.split ~axis:(-2) (Nx.dim (-2) joints) joints in
  let joints = List.map (Nx.squeeze ~axes:[ -2 ]) joints in
  Motion.translation (Motion.chain (joints @ [ home ]))

(* The angle of the turn between two poses, with a zero gradient at none. *)
let turned a b =
  Vector.length
    (Twist.angular (Motion.log (Motion.chain [ Motion.inverse a; b ])))

(* Where a ray meets the floor, and its start where it doesn't. *)
let landing ~start ~direction floor =
  let ray = Line.make ~point:start ~direction in
  let ~point, ~hit = Line.meet_plane ray floor in
  let ahead = Nx.greater_s (Nx.vecdot (Nx.sub point start) direction) 0. in
  let hit = Nx.logical_and hit ahead in
  Nx.where (Nx.unsqueeze ~axes:[ -1 ] hit) point start

open Space

(* What they compute. The programs are in float32, as their users'. *)

let single x = Nx.cast Nx.float32 x
let t xs = single (tensor xs)
let rows xs = Nx.stack (List.map t xs)

let along_z x y =
  Line.make ~point:(t [ x; y; 0. ]) ~direction:(t [ 0.; 0.; 1. ])

let shift x y z = Motion.of_translation (t [ x; y; z ])
let quarter = Motion.of_quaternion_wxyz (t [ 1.; 0.; 0.; 1. ])
let ground = Plane.make ~point:(t [ 0.; 0.; 0. ]) ~normal:(t [ 0.; 0.; 1. ])

(* An arm in the plane z = 0 whose two links of length 1 lie along x at rest. *)
let axes = Nx.stack [ along_z 0. 0.; along_z 1. 0. ]
let home = shift 2. 0. 0.
let bent = t [ Float.pi /. 2.; -.Float.pi /. 2. ]

let programs =
  [
    test "points of a camera in the world" (fun () ->
        let world_of_camera = Motion.chain [ shift 0. 0. 5.; quarter ] in
        check 1e-6
          [| 0.; 1.; 5.; -2.; 0.; 6. |]
          (carried world_of_camera (rows [ [ 1.; 0.; 0. ]; [ 0.; 2.; 1. ] ])));
    test "a step in the tool's frame and in the world's" (fun () ->
        let in_tool, in_world =
          tool_pose (shift 1. 0. 0.) (shift 0. 2. 0.) quarter (shift 1. 0. 0.)
        in
        check 1e-6 [| 1.; 3.; 0. |] (Motion.translation in_tool);
        check 1e-6 [| 2.; 2.; 0. |] (Motion.translation in_world));
    test "the mean height where rays meet a ball" (fun () ->
        (* Down on its top at 3, along x through its middle at 1, past it, away,
           and down from inside it to its bottom at -1. *)
        let a =
          rows
            [
              [ 0.; 0.; 9. ];
              [ -9.; 0.; 1. ];
              [ 5.; 0.; 9. ];
              [ 0.; 0.; 9. ];
              [ 0.; 0.; 2. ];
            ]
        in
        let b =
          rows
            [
              [ 0.; 0.; 8. ];
              [ -8.; 0.; 1. ];
              [ 5.; 0.; 8. ];
              [ 0.; 0.; 10. ];
              [ 0.; 0.; 1.5 ];
            ]
        in
        let height a b =
          mean_height a b
            ~center:(t [ 0.; 0.; 1. ])
            ~radius:(single (scalar 2.))
        in
        check 1e-6 [| 1. |] (height a b);
        finite "gradient" (Rune.grad' (fun a -> height a b) a));
    test "an arm's tool" (fun () ->
        let tip angles = Motion.translation (tool ~axes ~home angles) in
        check 1e-6 [| 2.; 0.; 0. |] (tip (t [ 0.; 0. ]));
        check 1e-6 [| 1.; 1.; 0. |] (tip bent);
        check 1e-6
          [| 2.; 0.; 0.; 1.; 1.; 0. |]
          (tips ~axes ~home (Nx.stack [ t [ 0.; 0. ]; bent ])));
    test "an arm's distance to a rail, and its gradient" (fun () ->
        Compiled.here ();
        (* The tip at (1, 1, 0) is 2 from the rail through (3, 1) along z. The
           first joint moves it along (-1, 1), and the second along y. *)
        let rail = along_z 3. 1. in
        let marks = rows [ [ 0.; 0.; 0. ] ] in
        check 1e-5 [| 4.; 0. |] (gradient ~axes ~home ~marks rail bent));
    test "three measures of one arm" (fun () ->
        let at = losses ~axes ~home ~marks:(rows [ [ 0.; 0.; 0. ] ]) in
        let losses =
          at
            ~goal:(t [ 1.; 1.; 3. ])
            ~rail:(along_z 3. 1.)
            ~table:
              (Plane.make ~point:(t [ 0.; 0.; -2. ]) ~normal:(t [ 0.; 0.; 1. ]))
            bent
        in
        check 1e-5 [| 9.; 4.; 4. |] (Nx.stack losses));
    test "a step of an environment" (fun () ->
        let s = { world_of_tool = shift 1. 0. 0.; rail = along_z 0. 0. } in
        let ~state, ~observation, ~reward, ~terminated =
          step () s (t [ 0.; 0.; 0.; -25.; 0.; 0. ])
        in
        check 1e-6 [| 0.5; 0.; 0. |] (Motion.translation state.world_of_tool);
        (* The rail through (-0.5, 0, 0) along z. *)
        check 1e-6 [| 0.; 0.; 1.; 0.; 0.5; 0. |] observation;
        check 1e-6 [| -0.5 |] reward;
        is_hit ~msg:"terminated" false terminated);
    test "the gaps of a scene" (fun () ->
        let scene =
          scene
            ~corners:(rows [ [ 0.; 0.; 1. ] ])
            ~walls:(Nx.unsqueeze ~axes:[ 0 ] ground)
            ~balls:(rows [ [ 0.; 0.; 9.; 38.5; 1. ] ])
        in
        check 1e-5
          [| 3.; 4.; 3.; 0.; 1.; 6. |]
          (gaps scene (rows [ [ 0.; 0.; 4. ]; [ 0.; 0.; 1. ] ]));
        (* (4 - 81) / 2 and (4 - 64) / 2 for the ball of radius 2. *)
        check 1e-5
          [| -0.5; 0.; -38.5; 0.; -1.; -30. |]
          (logits
             (Sphere.of_point (rows [ [ 0.; 0.; 0. ]; [ 0.; 0.; 1. ] ]))
             scene));
    test "formulas of the algebra" (fun () ->
        let l = along_z 1. 0. in
        check 1e-6 [| 0.; 0.; -1.; 0.; 1.; 0. |] (mirror ground l);
        let a = quarter and b = shift 0. 3. 0. in
        same 1e-6 (Line.move (Motion.chain [ a; b ]) l) (move_by_both a b l));
    test "free numbers fitted to lines" (fun () ->
        let marks = rows [ [ 0.; 0.; 0. ]; [ 1.; 0.; 0. ]; [ 0.; 1.; 0. ] ] in
        let m = Motion.chain [ shift 1. 2. 3.; quarter ] in
        let targets =
          Line.move m
            (Line.make ~point:marks
               ~direction:
                 (rows [ [ 0.; 0.; 1. ]; [ 0.; 1.; 0. ]; [ 1.; 1.; 1. ] ]))
        in
        check 1e-10 [| 0. |] (fit marks targets (Nx.mul_s m (-3.)));
        let start = t [ 1.; 0.; 0.; 0.; 0.; 0.; 0.; 0. ] in
        finite "gradient" (Rune.grad' (fit marks targets) start);
        greater float_exact ~than:0.1 (Nx.item [] (fit marks targets start)));
    test "a camera's residuals, at its poses and near them" (fun () ->
        let cameras =
          Nx.stack
            [
              shift 0. 0. (-4.);
              Motion.chain
                [
                  shift (-4.) 0. 0.;
                  Motion.of_axis_angle
                    ~axis:(t [ 0.; 1.; 0. ])
                    ~angle:(single (scalar (Float.pi /. 2.)));
                ];
            ]
        in
        let points = rows [ [ 0.; 0.; 0. ]; [ 1.; 2.; 0. ] ] in
        let int xs =
          Nx.create Nx.int64
            [| List.length xs |]
            (Array.of_list (List.map Int64.of_int xs))
        in
        let residuals cameras =
          residuals ~cameras ~points
            ~camera:(int [ 0; 0; 1 ])
            ~point:(int [ 0; 1; 1 ])
            ~focal:100.
            ~pixels:(rows [ [ 0.; 0. ]; [ 25.; 50. ]; [ 0.; 40. ] ])
        in
        (* The second camera looks along x, and sees z on its left. *)
        check 1e-4 (Array.make 6 0.) (residuals cameras);
        let still = Nx.zeros Nx.float32 [| 2; 6 |] in
        same 1e-4 (residuals cameras) (residuals (retract cameras still));
        finite "jacobian"
          (Rune.jacfwd' (fun s -> residuals (retract cameras s)) still));
    test "a point from two rays" (fun () ->
        let ray p q = Line.through (t p) (t q) in
        let point, gap =
          triangulate
            (ray [ 0.; 0.; 0. ] [ 1.; 0.; 0. ])
            (ray [ 3.; -4.; 1. ] [ 3.; 4.; 1. ])
        in
        check 1e-6 [| 3.; 0.; 0.5 |] point;
        check 1e-6 [| 1. |] gap);
    test "the first ball a ray meets" (fun () ->
        let ball c r = Sphere.make ~center:(t c) ~radius:(single (scalar r)) in
        let balls =
          Nx.stack
            [
              ball [ 9.; 0.; 0. ] 1.;
              ball [ 5.; 0.; 0. ] 2.;
              ball [ -3.; 0.; 0. ] 1.;
            ]
        in
        let hit, point, normal =
          first_hit
            ~eye:(t [ 0.; 0.; 0. ])
            ~pixels:(rows [ [ 1.; 0.; 0. ]; [ -1.; 0.; 0. ]; [ 0.; 0.; 1. ] ])
            ~balls
        in
        equal (array bool) [| true; true; false |] (Nx.to_array hit);
        let met x = Nx.slice [ Nx.R (0, 2) ] x in
        check 1e-6 [| 3.; 0.; 0.; -2.; 0.; 0. |] (met point);
        check 1e-6 [| -1.; 0.; 0.; 1.; 0.; 0. |] (met normal);
        (* From inside the second ball, which hides the others. *)
        let hit, point, normal =
          first_hit
            ~eye:(t [ 5.; 0.; 0. ])
            ~pixels:(rows [ [ 6.; 0.; 0. ]; [ 4.; 0.; 0. ] ])
            ~balls
        in
        equal (array bool) [| true; true |] (Nx.to_array hit);
        check 1e-6 [| 7.; 0.; 0.; 3.; 0.; 0. |] point;
        check 1e-6 [| 1.; 0.; 0.; -1.; 0.; 0. |] normal);
    test "a wheel on the ground" (fun () ->
        (* Its axle is along y. It rolls along x at 2 without slipping, on a
           radius of 1. *)
        let world_of_hub = shift 5. 0. 1. in
        let twist_of_hub =
          Twist.make ~angular:(t [ 0.; 2.; 0. ]) ~linear:(t [ 2.; 0.; 0. ])
        in
        let rim, gap, slip, hit =
          contact ~world_of_hub ~twist_of_hub
            ~axle:(t [ 0.; 1.; 0. ])
            ~radius:(single (scalar 1.))
            ~ground
        in
        is_hit true hit;
        check 1e-6 [| 5.; 0.; 0. |] rim;
        check 1e-6 [| 0. |] gap;
        check 1e-6 [| 0.; 0.; 0. |] slip);
    test "the turn between two poses" (fun () ->
        let a = shift 1. 2. 3. in
        let b = Motion.chain [ shift 7. 0. 0.; quarter ] in
        check 1e-6 [| Float.pi /. 2. |] (turned a b);
        check 1e-6 [| 0. |] (turned b b);
        check 0. (Array.make 8 0.) (Rune.grad' (fun b -> turned a b) a));
    test "a landing, and the start where there is none" (fun () ->
        let start = t [ 0.; 0.; 2. ] in
        (* Down, up and level. The line of the second meets the floor behind the
           start. *)
        let directions =
          rows [ [ 1.; 0.; -1. ]; [ 1.; 0.; 1. ]; [ 1.; 0.; 0. ] ]
        in
        let landing direction = landing ~start ~direction ground in
        check 1e-6 [| 2.; 0.; 0.; 0.; 0.; 2.; 0.; 0.; 2. |] (landing directions);
        let gradient = Rune.grad' (fun d -> Nx.sum (landing d)) directions in
        finite "gradient" gradient;
        check 0. (Array.make 6 0.) (Nx.slice [ Nx.R (1, 3) ] gradient));
  ]

let () = exit (run "hvel examples" [ group "programs" programs ])
