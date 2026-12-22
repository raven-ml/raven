(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Windtrap
open Hvel
open Space

let suite =
  [
    test "move turns and does not shift" (fun () ->
        let m =
          { axis = (0., 0., 1.); angle = Float.pi /. 2.; shift = (10., 0., 0.) }
        in
        check 1e-15 [| -2.; 1.; 3. |]
          (Vector.move (motion m) (tensor [ 1.; 2.; 3. ])));
    prop "move agrees with the formula of a turn" (Gen.pair rigid place)
      (fun (m, v) ->
        same 1e-13 (of_v (turn m v)) (Vector.move (motion m) (of_v v)));
    prop "a vector joins two points" (Gen.triple rigid place place)
      (fun (m, p, q) ->
        let m = motion m in
        same 1e-13
          (Nx.sub (Point.move m (of_v q)) (Point.move m (of_v p)))
          (Vector.move m (of_v (q -: p))));
    test "length" (fun () ->
        let v = tensor [ 2.; 3.; -6. ] in
        check 0. [| 7. |] (Vector.length v);
        check 1e-15
          [| 2. /. 7.; 3. /. 7.; -6. /. 7. |]
          (Rune.grad' Vector.length v));
    test "a length of zero has a zero gradient" (fun () ->
        let v = tensor [ 0.; 0.; 0. ] in
        check 0. [| 0. |] (Vector.length v);
        check 0. [| 0.; 0.; 0. |] (Rune.grad' Vector.length v);
        finite "second derivatives" (Rune.jacfwd' (Rune.grad' Vector.length) v));
    test "a NaN is not hidden" (fun () ->
        nan_all (Vector.length (tensor [ 1.; Float.nan; 0. ])));
  ]

let () = exit (run "hvel vector" [ group "vectors" suite ])
