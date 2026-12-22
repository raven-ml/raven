(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* A camera on a robot's hand sees a part. Where is the part in the room, and
   what move brings the hand in front of it? Lengths are in metres. *)

open Hvel

let vec xs = Nx.create Nx.float32 [| List.length xs |] (Array.of_list xs)
let shift x y z = Motion.of_translation (vec [ x; y; z ])

let turn axis degrees =
  let angle = Nx.scalar Nx.float32 (degrees *. Float.pi /. 180.) in
  Motion.of_axis_angle ~axis:(vec axis) ~angle

let show name x =
  (* Adding 0. turns the -0. of a rounded number into 0. *)
  let number x =
    Printf.sprintf "%7.3f" ((Float.round (x *. 1000.) /. 1000.) +. 0.)
  in
  let numbers = List.map number (Array.to_list (Nx.to_array x)) in
  Printf.printf "%-28s %s\n" name (String.concat " " numbers)

(* The robot reports the hand's pose in the room. Its z axis points down. *)
let room_of_hand = Motion.chain [ shift 0.5 0.2 0.6; turn [ 1.; 0.; 0. ] 180. ]

(* The camera is bolted 8 cm to the hand's side, tilted by 20 degrees. *)
let hand_of_camera =
  Motion.chain [ shift 0.08 0. 0.; turn [ 0.; 1.; 0. ] (-20.) ]

(* A detector gives the part's pose in the camera's frame. *)
let camera_of_part =
  Motion.chain [ shift 0.05 (-0.03) 0.45; turn [ 1.; 2.; 0. ] 30. ]

(* The hand must stop 12 cm before the part, a quarter turn about its z axis. *)
let part_of_next = Motion.chain [ shift 0. 0. (-0.12); turn [ 0.; 0.; 1. ] 90. ]

let () =
  let room_of_part =
    Motion.chain [ room_of_hand; hand_of_camera; camera_of_part ]
  in
  show "part in the room" (Motion.translation room_of_part);

  (* The same motions in a wrong order also give three plausible numbers. *)
  let wrong = Motion.chain [ room_of_hand; camera_of_part; hand_of_camera ] in
  show "a wrong order" (Motion.translation wrong);

  (* The next pose of the hand, in the room and from where it is now. *)
  let room_of_next = Motion.chain [ room_of_part; part_of_next ] in
  let hand_of_next =
    Motion.chain [ Motion.inverse room_of_hand; room_of_next ]
  in
  show "hand's next place" (Motion.translation room_of_next);
  show "shift in the hand's frame" (Motion.translation hand_of_next);
  let twist = Motion.log hand_of_next in
  show "turn, in degrees"
    (Nx.mul_s (Vector.length (Twist.angular twist)) (180. /. Float.pi));

  (* A quarter, a half and three quarters of the way, turning about one axis. *)
  List.iter
    (fun t ->
      let m =
        Motion.interpolate room_of_hand room_of_next (Nx.scalar Nx.float32 t)
      in
      show (Printf.sprintf "at %.2f of the way" t) (Motion.translation m))
    [ 0.25; 0.5; 0.75 ]
