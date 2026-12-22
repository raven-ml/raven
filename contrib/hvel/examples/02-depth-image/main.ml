(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* The depth image of a floor, a wall and two balls: for each pixel, the
   distance to the first thing its ray meets. Lengths are in metres. *)

open Hvel

let vec xs = Nx.create Nx.float32 [| List.length xs |] (Array.of_list xs)
let height, width = (15, 48)

(* The camera is 1.2 m above the floor and looks along y. The pixels lie on a
   rectangle 1 m ahead of it, 1.6 m wide and 1 m high. *)
let eye = vec [ 0.; 0.; 1.2 ]

let pixels =
  Nx.init Nx.float32 [| height; width; 3 |] (fun i ->
      let across = (Float.of_int i.(1) +. 0.5) /. Float.of_int width in
      let down = (Float.of_int i.(0) +. 0.5) /. Float.of_int height in
      match i.(2) with
      | 0 -> 1.6 *. (across -. 0.5)
      | 1 -> 1.
      | _ -> 1.2 +. 0.5 -. down)

let floor = Plane.make ~point:(vec [ 0.; 0.; 0. ]) ~normal:(vec [ 0.; 0.; 1. ])
let wall = Plane.make ~point:(vec [ 0.; 6.4; 0. ]) ~normal:(vec [ 0.; -1.; 0. ])

let ball center radius =
  Sphere.make ~center:(vec center) ~radius:(Nx.scalar Nx.float32 radius)

let near = ball [ -0.6; 3.; 0.6 ] 0.6
let far = ball [ 1.1; 4.; 0.9 ] 0.9
let rays = Line.through eye pixels
let ahead = Line.direction rays

(* How far along its ray each pixel sees [point], and infinity where the ray
   misses or the point is behind the camera. *)
let depth ~point ~hit =
  let t = Nx.vecdot (Nx.sub point eye) ahead in
  let seen = Nx.logical_and hit (Nx.greater_s t 0.) in
  Nx.where seen t (Nx.full_like t Float.infinity)

let to_plane plane =
  let ~point, ~hit = Line.meet_plane rays plane in
  depth ~point ~hit

(* The camera is outside the balls, so it sees where a ray enters. *)
let to_ball ball =
  let ~enter, ~leave:_, ~hit = Line.meet_sphere rays ball in
  depth ~point:enter ~hit

let () =
  let depths =
    Nx.stack [ to_plane floor; to_plane wall; to_ball near; to_ball far ]
  in
  let first = Nx.argmin ~axis:0 depths in
  let depth = Nx.min ~axes:[ 0 ] depths in
  for i = 0 to height - 1 do
    for j = 0 to width - 1 do
      print_char ".#ox".[Int64.to_int (Nx.item [ i; j ] first)]
    done;
    print_newline ()
  done;
  List.iter
    (fun (name, i, j) ->
      Printf.printf "%-20s %.3f m\n" name (Nx.item [ i; j ] depth))
    [
      ("the middle", 7, 24);
      ("the near ball", 9, 17);
      ("the floor's corner", 14, 0);
    ]
