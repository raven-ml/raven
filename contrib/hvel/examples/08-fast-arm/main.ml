(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* The arm of [03-arm], written for one robot. Its hinges lie along the axes and
   its lengths are known when the program is written, so the formula has less to
   compute than [Motion.around], which turns about any line. Lengths are in
   metres and angles in radians. *)

open Hvel

let vec xs = Nx.create Nx.float32 [| List.length xs |] (Array.of_list xs)

let show name x =
  (* Adding 0. turns the -0. of a rounded number into 0. *)
  let number x =
    Printf.sprintf "%7.3f" ((Float.round (x *. 1000.) /. 1000.) +. 0.)
  in
  let numbers = List.map number (Array.to_list (Nx.to_array x)) in
  Printf.printf "%-24s %s\n" name (String.concat " " numbers)

(* The arm for one robot *)

(* The tool's place, and the Jacobian whose columns are its velocity when one
   hinge turns by 1 rad/s. The vectors [x], [y] and [z] turn with the arm, and
   [z] runs along the links. A product by a float that is zero or one runs no
   operation. *)
let tip_and_rates angles =
  let open Algebra in
  let cosine i = of_number (Nx.cos (Nx.get [ i ] angles)) in
  let sine i = of_number (Nx.sin (Nx.get [ i ] angles)) in
  (* [turn i a b] turns [a] towards [b], and [b] away from [a]. *)
  let turn i a b =
    ((cosine i * a) + (sine i * b), (cosine i * b) - (sine i * a))
  in
  let x = blade [ E 1 ] and y = blade [ E 2 ] and up = blade [ E 3 ] in
  let x, y = turn 0 x y in
  let shoulder = of_float 0.3 * up in
  let z, x = turn 1 up x in
  let elbow = shoulder + (of_float 0.4 * z) in
  let z, _ = turn 2 z x in
  let tip = elbow + (of_float 0.4 * z) in
  (* The cross product of the hinge's axis and the way from it to the tip. *)
  let rate axis hinge =
    wedge axis (tip - hinge) * reverse (blade [ E 1; E 2; E 3 ])
  in
  let vector = write [ [ E 1 ]; [ E 2 ]; [ E 3 ] ] in
  let rates = [ rate up shoulder; rate y shoulder; rate y elbow ] in
  (vector tip, Nx.stack ~axis:1 (List.map vector rates))

(* The plain arm *)

(* Each hinge where it is at rest, and the tool. *)
let hinges =
  let up = vec [ 0.; 0.; 1. ] and across = vec [ 0.; 1.; 0. ] in
  [
    Line.make ~point:(vec [ 0.; 0.; 0. ]) ~direction:up;
    Line.make ~point:(vec [ 0.; 0.; 0.3 ]) ~direction:across;
    Line.make ~point:(vec [ 0.; 0.; 0.7 ]) ~direction:across;
  ]

let tool_at_rest = Motion.of_translation (vec [ 0.; 0.; 1.1 ])

let plain angles =
  let identity = Motion.of_translation (vec [ 0.; 0.; 0. ]) in
  let carry before (i, hinge) =
    let turn = Motion.around hinge ~angle:(Nx.get [ i ] angles) in
    (Motion.chain [ before; turn ], Line.move before hinge)
  in
  let numbered = List.mapi (fun i hinge -> (i, hinge)) hinges in
  let turned, hinges = List.fold_left_map carry identity numbered in
  let tip = Motion.translation (Motion.chain [ turned; tool_at_rest ]) in
  let rates = List.map (fun hinge -> Twist.velocity hinge tip) hinges in
  (tip, Nx.stack ~axis:1 rates)

(* The program *)

let postures =
  [ [ 0.; 0.; 0. ]; [ 0.4; 0.9; 0.7 ]; [ -2.; 1.5; -2.2 ]; [ 3.; -0.6; 1.9 ] ]

let () =
  let greatest_gap a b = Nx.item [] (Nx.max (Nx.abs (Nx.sub a b))) in
  let check posture =
    let angles = vec posture in
    let tip, jacobian = tip_and_rates angles in
    let plain_tip, plain_jacobian = plain angles in
    show "tool" tip;
    Printf.printf "%-24s %b\n" "as the plain arm to 1e-6"
      (greatest_gap tip plain_tip < 1e-6
      && greatest_gap jacobian plain_jacobian < 1e-6)
  in
  List.iter check postures
