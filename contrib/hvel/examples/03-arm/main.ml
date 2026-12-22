(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* An arm of three hinges: where its tool is, how fast it moves for given rates
   of the joints, and the rates that move it as asked. Lengths are in metres,
   angles in radians and times in seconds. *)

open Hvel

let vec xs = Nx.create Nx.float32 [| List.length xs |] (Array.of_list xs)

let show name x =
  (* Adding 0. turns the -0. of a rounded number into 0. *)
  let number x =
    Printf.sprintf "%7.3f" ((Float.round (x *. 1000.) /. 1000.) +. 0.)
  in
  let numbers = List.map number (Array.to_list (Nx.to_array x)) in
  Printf.printf "%-26s %s\n" name (String.concat " " numbers)

(* The hinges when every angle is 0. The arm then stands straight up. *)
let hinges =
  let up = vec [ 0.; 0.; 1. ] and across = vec [ 0.; 1.; 0. ] in
  [
    Line.make ~point:(vec [ 0.; 0.; 0. ]) ~direction:up;
    Line.make ~point:(vec [ 0.; 0.; 0.3 ]) ~direction:across;
    Line.make ~point:(vec [ 0.; 0.; 0.7 ]) ~direction:across;
  ]

let tool_at_rest = Motion.of_translation (vec [ 0.; 0.; 1.1 ])

(* Each hinge turns about its line at rest, and carries those after it. *)
let turns angles =
  List.mapi
    (fun i hinge -> Motion.around hinge ~angle:(Nx.get [ i ] angles))
    hinges

let tool angles = Motion.chain (turns angles @ [ tool_at_rest ])

(* Where each hinge is now: moved by the turns before it. *)
let hinges_now angles =
  let still = Motion.of_translation (vec [ 0.; 0.; 0. ]) in
  let carry before (hinge, turn) =
    (Motion.chain [ before; turn ], Line.move before hinge)
  in
  snd (List.fold_left_map carry still (List.combine hinges (turns angles)))

let () =
  let angles = vec [ 0.4; 0.9; 0.7 ] in
  let place angles = Motion.translation (tool angles) in
  show "tool" (place angles);

  (* The numbers of a line are the twist that turns about it at 1 rad/s. The
     velocity of the tool, for that rate, is a column of the Jacobian. *)
  let columns =
    List.map
      (fun hinge -> Twist.velocity hinge (place angles))
      (hinges_now angles)
  in
  let jacobian = Nx.stack ~axis:1 columns in
  let differentiated = Rune.jacfwd' place angles in
  Printf.printf "greatest difference with rune's Jacobian under 1e-6: %b\n"
    (Nx.item [] (Nx.max (Nx.abs (Nx.sub jacobian differentiated))) < 1e-6);

  (* Joint rates to a velocity, and a velocity to joint rates. *)
  show "velocity at (1, 0, 0)" (Nx.matmul jacobian (vec [ 1.; 0.; 0. ]));
  let rates = Nx.solve jacobian (vec [ 0.1; 0.; 0. ]) in
  show "rates for 0.1 along x" rates;
  let later = Nx.add angles (Nx.mul_s rates 0.1) in
  show "tool 0.1 s later" (place later)
