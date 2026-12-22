(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* An arm of seven hinges puts its tool between two boards of a shelf without
   touching them. The program finds the seven angles. Lengths are in metres and
   angles in radians. *)

open Hvel

let vec xs = Nx.create Nx.float32 [| List.length xs |] (Array.of_list xs)
let rows xs = Nx.stack (List.map vec xs)
let shift x y z = Motion.of_translation (vec [ x; y; z ])

(* The arm at rest *)

(* At rest every angle is 0 and the arm stands straight up. The hinges turn in
   turn about the upright and about a line across it: [7; 6]. *)
let hinges =
  let up = [ 0.; 0.; 1. ] and across = [ 0.; 1.; 0. ] in
  let heights = [ 0.; 0.3; 0.3; 0.7; 0.7; 1.1; 1.1 ] in
  Line.make
    ~point:(rows (List.map (fun z -> [ 0.; 0.; z ]) heights))
    ~direction:(rows [ up; across; up; across; up; across; up ])

let limits = vec [ 3.0; 2.1; 3.0; 2.1; 3.0; 2.1; 3.0 ]
let tool_at_rest = shift 0. 0. 1.25

(* Balls that cover the arm: the hinge that carries each, counted from 0, its
   center at rest and its radius. *)
let ball_hinge, ball_center, ball_radius =
  let along hinge ~from ~upto ~radius n =
    let step = (upto -. from) /. Float.of_int (n - 1) in
    List.init n (fun i ->
        (hinge, [ 0.; 0.; from +. (step *. Float.of_int i) ], radius))
  in
  let balls =
    along 1 ~from:0.3 ~upto:0.7 ~radius:0.07 6
    @ along 3 ~from:0.7 ~upto:1.1 ~radius:0.06 6
    @ along 5 ~from:1.1 ~upto:1.2 ~radius:0.05 3
  in
  let hinge =
    Array.of_list (List.map (fun (h, _, _) -> Int64.of_int h) balls)
  in
  ( Nx.create Nx.int64 [| Array.length hinge |] hinge,
    rows (List.map (fun (_, center, _) -> center) balls),
    vec (List.map (fun (_, _, radius) -> radius) balls) )

(* The arm, moved *)

(* [placed angles] has, for each hinge, the motion that takes what it carries
   from its place at rest to its place now: [7; 8]. *)
let placed angles =
  let turns = Nx.split ~axis:0 7 (Motion.around hinges ~angle:angles) in
  let carry before turn =
    let now = Motion.chain [ before; turn ] in
    (now, now)
  in
  let _, placed = List.fold_left_map carry (shift 0. 0. 0.) turns in
  Nx.concatenate ~axis:0 placed

let tool placed = Motion.chain [ Nx.get [ 6 ] placed; tool_at_rest ]

(* The shelf *)

(* Its two boards and its back: the centers of three boxes and half their
   sides. *)
let box_center =
  rows [ [ 0.6; 0.; 0.42 ]; [ 0.6; 0.; 0.82 ]; [ 0.81; 0.; 0.6 ] ]

let box_half =
  rows [ [ 0.2; 0.4; 0.01 ]; [ 0.2; 0.4; 0.01 ]; [ 0.01; 0.4; 0.6 ] ]

let room_of_box = Motion.of_translation box_center

(* The distance from a point to a box, negative inside. In the box's own frame
   its sides are flat along the axes. *)
let box_distance room_of_box ~half p =
  let p = Point.move (Motion.inverse room_of_box) p in
  let past = Nx.sub (Nx.abs p) half in
  let outside = Vector.length (Nx.maximum_s past 0.) in
  let inside = Nx.minimum_s (Nx.max ~axes:[ -1 ] past) 0. in
  Nx.add outside inside

(* From each ball to each box, [15; 3], negative where they overlap. *)
let clearance placed =
  let centers = Point.move (Nx.take ~axis:0 ball_hinge placed) ball_center in
  let centers = Nx.unsqueeze ~axes:[ 1 ] centers in
  Nx.sub
    (box_distance room_of_box ~half:box_half centers)
    (Nx.unsqueeze ~axes:[ 1 ] ball_radius)

(* The posture *)

(* The tool points along x, into the shelf. *)
let room_of_goal =
  let quarter = Nx.scalar Nx.float32 (Float.pi /. 2.) in
  Motion.chain
    [
      shift 0.72 0.1 0.62;
      Motion.of_axis_angle ~axis:(vec [ 0.; 1.; 0. ]) ~angle:quarter;
    ]

(* The twist from the goal to the tool, zero where the tool is on the goal. *)
let miss placed =
  Motion.log (Motion.chain [ Motion.inverse room_of_goal; tool placed ])

(* How much of [enough] is missing from [x]. *)
let lack ~enough x = Nx.maximum_s (Nx.add_s (Nx.neg x) enough) 0.

(* What a good posture makes zero. *)
let residuals ~avoid angles =
  let placed = placed angles in
  let room = Nx.sub limits (Nx.abs angles) in
  let clearance = Nx.flatten (clearance placed) in
  Nx.concatenate ~axis:0
    [
      miss placed;
      lack ~enough:0.05 room;
      Nx.mul_s (lack ~enough:0.03 clearance) (if avoid then 5. else 0.);
    ]

(* A damped step of Gauss and Newton on the sum of their squares. *)
let step ~avoid angles =
  let residuals = residuals ~avoid in
  let jacobian = Rune.jacfwd' residuals angles in
  let transposed = Nx.matrix_transpose jacobian in
  let damping = Nx.mul_s (Nx.eye Nx.float32 7) 0.01 in
  let normal = Nx.add (Nx.matmul transposed jacobian) damping in
  Nx.sub angles (Nx.solve normal (Nx.matmul transposed (residuals angles)))

let solve ~avoid starts =
  let step = Rune.jit' (Rune.vmap' (step ~avoid)) in
  let angles = ref starts in
  for _ = 1 to 100 do
    angles := step !angles
  done;
  !angles

(* The program *)

(* The solver goes downhill from where it starts, so it starts from three
   postures. All are bent forward, with the forearm to one side, straight and to
   the other. *)
let names = [ "right"; "straight"; "left" ]

let starts =
  let start roll = [ 0.; 0.8; roll; -1.5; 0.; 0.5; 0. ] in
  rows (List.map start [ -1.5; 0.; 1.5 ])

let least x = Nx.item [] (Nx.min x)
let centimetres clearance = 100. *. least clearance

(* The least distance to the shelf on the way from one posture to another, at
   101 postures evenly spaced in the angles. *)
let on_the_way from upto =
  let t = Nx.unsqueeze ~axes:[ 1 ] (Nx.linspace Nx.float32 0. 1. 101) in
  let way = Nx.add from (Nx.mul t (Nx.sub upto from)) in
  Rune.vmap' (fun angles -> Nx.min (clearance (placed angles))) way

let report found =
  Printf.printf "%-10s %5s %9s %10s\n" "start" "goal" "there" "on the way";
  List.iteri
    (fun i name ->
      let from = Nx.get [ i ] starts and upto = Nx.get [ i ] found in
      let placed = placed upto in
      let on_goal = Nx.item [] (Nx.max (Nx.abs (miss placed))) < 0.001 in
      Printf.printf "%-10s %5s %6.1f cm %7.1f cm\n" name
        (if on_goal then "yes" else "no")
        (centimetres (clearance placed))
        (centimetres (on_the_way from upto)))
    names

let () =
  print_endline "Distance to the shelf, blind to it:";
  report (solve ~avoid:false starts);
  print_endline "Distance to the shelf, with 3 cm to keep:";
  report (solve ~avoid:true starts)
