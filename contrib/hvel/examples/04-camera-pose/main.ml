(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Where is a camera, from one picture of six marks whose places are known? Each
   mark lies on the ray through its pixel, so the pose is the one that brings
   the rays closest to the marks. Lengths are in metres. *)

open Hvel

let vec xs = Nx.create Nx.float32 [| List.length xs |] (Array.of_list xs)
let rows xs = Nx.stack (List.map vec xs)

let marks_in_room =
  rows
    [
      [ 0.; 0.; 0. ];
      [ 1.; 0.; 0. ];
      [ 1.; 1.; 0. ];
      [ 0.; 1.; 0.5 ];
      [ 0.5; 0.; 1. ];
      [ 1.; 0.5; 0.8 ];
    ]

(* The pose to find, which makes the picture and is not used after. *)
let truth = Motion.exp (vec [ 0.3; -0.2; 0.5; 0.4; 0.3; -3. ])

(* A pinhole camera at the origin of its frame looks along z. Its rays go
   through the pixels, here on the plane 1 m ahead of it. *)
let pixels =
  let seen = Point.move (Motion.inverse truth) marks_in_room in
  Nx.div seen (Nx.slice [ Nx.A; Nx.R (2, 3) ] seen)

let rays_in_camera = Line.through (vec [ 0.; 0.; 0. ]) pixels

(* From each mark to the nearest point of its ray. *)
let gaps room_of_camera =
  let rays = Line.move room_of_camera rays_in_camera in
  Nx.flatten (Nx.sub marks_in_room (Line.closest rays marks_in_room))

(* A step is a twist in the camera's frame. Its six numbers are free, and the
   zero twist stands still, so the solver works on them. *)
let stepped room_of_camera twist =
  Motion.chain [ room_of_camera; Motion.exp twist ]

let step =
  Rune.jit' (fun room_of_camera ->
      let gaps twist = gaps (stepped room_of_camera twist) in
      let still = Nx.zeros Nx.float32 [| 6 |] in
      let jacobian = Rune.jacfwd' gaps still in
      let normal = Nx.matmul (Nx.matrix_transpose jacobian) in
      let twist = Nx.solve (normal jacobian) (Nx.neg (normal (gaps still))) in
      Motion.normalize (stepped room_of_camera twist))

let () =
  let error pose =
    let twist = Motion.log (Motion.chain [ Motion.inverse truth; pose ]) in
    let part f = Nx.item [] (Vector.length (f twist)) in
    (1000. *. part Twist.linear, 180. /. Float.pi *. part Twist.angular)
  in
  let pose = ref (Motion.of_translation (vec [ 0.5; 0.5; -2. ])) in
  for i = 0 to 5 do
    let shift, turn = error !pose in
    Printf.printf "step %d: %5.0f mm %5.1f degrees\n" i shift turn;
    pose := step !pose
  done
