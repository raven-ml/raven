(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Windtrap
open Hvel
open Space

let suite =
  [
    test "move turns, then shifts" (fun () ->
        (* A quarter turn around z, then (10, 0, 0). *)
        let m =
          { axis = (0., 0., 1.); angle = Float.pi /. 2.; shift = (10., 0., 0.) }
        in
        check 1e-14 [| 8.; 1.; 3. |]
          (Point.move (motion m) (tensor [ 1.; 2.; 3. ])));
    prop "move agrees with the formula of a turn" (Gen.pair rigid place)
      (fun (m, p) ->
        same 1e-13 (of_v (apply m p)) (Point.move (motion m) (of_v p)));
    prop "move agrees with 4 by 4 matrices" (Gen.pair rigid place)
      (fun (m, ((x, y, z) as p)) ->
        let m = motion m in
        let q = Nx.matmul (Motion.to_matrix m) (tensor [ x; y; z; 1. ]) in
        same 1e-13 (Nx.slice [ Nx.R (0, 3) ] q) (Point.move m (of_v p)));
    test "distance" (fun () ->
        check 0. [| 7. |]
          (Point.distance (tensor [ 1.; 2.; 3. ]) (tensor [ 3.; 5.; 9. ])));
    test "a distance of zero has a zero gradient" (fun () ->
        let p = tensor [ 1.; 2.; 3. ] in
        check 0. [| 0. |] (Point.distance p p);
        check 0. [| 0.; 0.; 0. |] (Rune.grad' (Point.distance p) p);
        finite "second derivatives"
          (Rune.jacfwd' (Rune.grad' (Point.distance p)) p));
    test "float32 keeps a distance far from the origin" (fun () ->
        let point xs = Nx.cast Nx.float32 (tensor xs) in
        check 0. [| 0.5 |]
          (Point.distance (point [ 1e6; 0.; 0. ]) (point [ 1e6; 0.; 0.5 ])));
  ]

let () = exit (run "hvel point" [ group "points" suite ])
