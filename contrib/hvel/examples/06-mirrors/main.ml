(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* A laser beam goes from mirror to mirror onto a screen. hvel has no function
   for a mirror, and [Algebra] writes one in a line. Lengths are in metres. *)

open Hvel

let vec xs = Nx.create Nx.float32 [| List.length xs |] (Array.of_list xs)

let show name x =
  (* Adding 0. turns the -0. of a rounded number into 0. *)
  let number x =
    Printf.sprintf "%7.3f" ((Float.round (x *. 1000.) /. 1000.) +. 0.)
  in
  let numbers = List.map number (Array.to_list (Nx.to_array x)) in
  Printf.printf "%-22s %s\n" name (String.concat " " numbers)

(* The image of a line in a mirror, along the image of its direction: the path
   of a beam once it has left the mirror. *)
let reflect mirror beam =
  Algebra.(to_line (-sandwich (of_plane mirror) (of_line beam)))

(* Two mirrors over one another, each tilted by about 45 degrees, take a beam
   along x up by 1 m, as in a periscope. *)
let lower = Plane.make ~point:(vec [ 2.; 0.; 0. ]) ~normal:(vec [ -1.; 0.; 1. ])

(* The upper mirror turns by [angle] about the line across the beam. *)
let upper angle =
  let axis =
    Line.make ~point:(vec [ 2.; 0.; 1. ]) ~direction:(vec [ 0.; 1.; 0. ])
  in
  let mirror =
    Plane.make ~point:(vec [ 2.; 0.; 1. ]) ~normal:(vec [ 1.; 0.; -1. ])
  in
  Plane.move (Motion.around axis ~angle) mirror

let screen =
  Plane.make ~point:(vec [ 5.; 0.; 0. ]) ~normal:(vec [ -1.; 0.; 0. ])

let laser =
  Line.make ~point:(vec [ 0.; 0.; 0. ]) ~direction:(vec [ 1.; 0.; 0. ])

let spot angle =
  let beam = reflect (upper angle) (reflect lower laser) in
  let ~point, ~hit = Line.meet_plane beam screen in
  Nx.where (Nx.unsqueeze ~axes:[ -1 ] hit) point (Nx.full_like point Float.nan)

let () =
  show "between the mirrors" (Line.direction (reflect lower laser));
  show "on the screen" (spot (Nx.scalar Nx.float32 0.));
  show "upper turned by 0.01" (spot (Nx.scalar Nx.float32 0.01));

  (* A mirror that turns by [a] turns the beam by [2 a]. *)
  let turned a =
    Line.direction
      (reflect (upper (Nx.scalar Nx.float32 a)) (reflect lower laser))
  in
  let cosine = Nx.item [] (Nx.vecdot (turned 0.) (turned 0.1)) in
  Printf.printf "%-22s %7.3f\n" "beam's turn for 0.1" (acos cosine)
