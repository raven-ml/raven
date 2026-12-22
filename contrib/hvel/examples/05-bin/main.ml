(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Four parts lie in a bin. They have one shape, a cloud of points, and each its
   own pose. Which are inside, and which stick through a side? Lengths are in
   metres. *)

open Hvel

let vec xs = Nx.create Nx.float32 [| List.length xs |] (Array.of_list xs)
let rows xs = Nx.stack (List.map vec xs)

(* A tube along z, 10 cm long and 2 cm in radius: 8 rings of 16 points. *)
let tube =
  Nx.init Nx.float32 [| 128; 3 |] (fun i ->
      let angle = 2. *. Float.pi *. Float.of_int (i.(0) mod 16) /. 16. in
      match i.(1) with
      | 0 -> 0.02 *. cos angle
      | 1 -> 0.02 *. sin angle
      | _ -> (0.1 *. Float.of_int (i.(0) / 16) /. 7.) -. 0.05)

(* The five sides of the bin, with normals to the inside: [5; 4]. *)
let sides =
  Plane.make
    ~point:
      (rows
         [
           [ 0.; 0.; 0. ];
           [ -0.2; 0.; 0. ];
           [ 0.2; 0.; 0. ];
           [ 0.; -0.15; 0. ];
           [ 0.; 0.15; 0. ];
         ])
    ~normal:
      (rows
         [
           [ 0.; 0.; 1. ];
           [ 1.; 0.; 0. ];
           [ -1.; 0.; 0. ];
           [ 0.; 1.; 0. ];
           [ 0.; -1.; 0. ];
         ])

(* Four poses, [4; 8]: a turn about an axis, then a shift. *)
let bin_of_part =
  let axis =
    rows [ [ 1.; 0.; 0. ]; [ 0.; 1.; 0. ]; [ 1.; 1.; 0. ]; [ 0.; 1.; 0. ] ]
  in
  let angle = vec [ 1.3; 0.2; 0.8; 1.5 ] in
  let place =
    rows
      [
        [ 0.; 0.; 0.05 ];
        [ 0.1; -0.05; 0.06 ];
        [ -0.1; 0.05; 0.06 ];
        [ 0.17; 0.02; 0.03 ];
      ]
  in
  Motion.chain
    [ Motion.of_translation place; Motion.of_axis_angle ~axis ~angle ]

let () =
  (* One motion for each part and its 128 points: [4; 1; 8] on [128; 3]. *)
  let points = Point.move (Nx.unsqueeze ~axes:[ 1 ] bin_of_part) tube in
  Format.printf "points: %a@." Nx.pp_shape (Nx.shape points);

  (* Each of those points and each side: [4; 128; 1; 3] on [5; 4]. *)
  let gaps = Plane.signed_distance sides (Nx.unsqueeze ~axes:[ 2 ] points) in
  Format.printf "gaps: %a@." Nx.pp_shape (Nx.shape gaps);

  (* The least gap of each part to each side. *)
  let least = Nx.min ~axes:[ 1 ] gaps in
  let names = [| "lower"; "left"; "right"; "front"; "back" |] in
  for i = 0 to 3 do
    let part = Nx.get [ i ] least in
    let side = Int64.to_int (Nx.item [] (Nx.argmin ~axis:0 part)) in
    let gap = 1000. *. Nx.item [ side ] part in
    if gap < 0. then
      Printf.printf "part %d is %.1f mm through the %s side\n" i (-.gap)
        names.(side)
    else
      Printf.printf "part %d is inside, %.1f mm from the %s side\n" i gap
        names.(side)
  done
