(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Windtrap
open Hvel
open Space

let pi = Float.pi
let half = Float.sqrt 0.5

(* [m] and [-m] are one motion. *)
let same_motion ?msg eps expected m =
  let e = floats expected and x = floats m in
  let agree = Array.fold_left ( +. ) 0. (Array.map2 ( *. ) e x) in
  check ?msg eps (Array.map (Float.copy_sign 1. agree |> Float.mul) e) m

(* Building *)

let along_z = tensor [ 0.; 0.; 1.; 0.; -1.; 0. ]

let building =
  [
    test "of_translation" (fun () ->
        check 0.
          [| 1.; 0.; 0.; 0.; 0.; 0.5; 1.; 1.5 |]
          (Motion.of_translation (tensor [ 1.; 2.; 3. ])));
    test "of_axis_angle is counterclockwise" (fun () ->
        let m =
          Motion.of_axis_angle
            ~axis:(tensor [ 0.; 0.; 5. ])
            ~angle:(scalar (pi /. 2.))
        in
        check 1e-15 [| half; 0.; 0.; half; 0.; 0.; 0.; 0. |] m;
        check 1e-15 [| 0.; 1.; 0. |] (Point.move m (tensor [ 1.; 0.; 0. ])));
    test "around turns about a line that has a place" (fun () ->
        (* The line through (1, 0, 0) along z. The origin is 1 to its left. *)
        let m = Motion.around along_z ~angle:(scalar (pi /. 2.)) in
        check 1e-15 [| 1.; -1.; 0. |] (Point.move m (tensor [ 0.; 0.; 0. ]));
        same 1e-15 along_z (Line.move m along_z));
    test "of_quaternion_wxyz takes any length" (fun () ->
        let m = Motion.of_quaternion_wxyz (tensor [ 3.; 0.; 0.; 3. ]) in
        check 1e-15 [| half; 0.; 0.; half; 0.; 0.; 0.; 0. |] m);
    test "a motion's numbers are two quaternions" (fun () ->
        (* A quarter turn around x, then a shift by (1, 2, 3). *)
        let turn = Motion.of_quaternion_wxyz (tensor [ 1.; 1.; 0.; 0. ]) in
        let shift = Motion.of_translation (tensor [ 1.; 2.; 3. ]) in
        let c = half /. 2. in
        check 1e-15
          [| half; half; 0.; 0.; -.c; c; 5. *. c; c |]
          (Motion.chain [ shift; turn ]));
    prop "a turn, then a shift" rigid (fun m ->
        let turn =
          Motion.of_axis_angle ~axis:(of_v m.axis) ~angle:(scalar m.angle)
        in
        let shift = Motion.of_translation (of_v m.shift) in
        same 1e-14 (motion m) (Motion.chain [ shift; turn ]));
  ]

(* Matrices *)

let matrix m =
  let column v w = list v @ [ w ] in
  let axis v = column (turn m v) 0. in
  Nx.stack ~axis:1
    (List.map tensor
       [
         axis (1., 0., 0.);
         axis (0., 1., 0.);
         axis (0., 0., 1.);
         column m.shift 1.;
       ])

(* Turns after which each of the four numbers of the quaternion is the greatest,
   and some where two or four are equal. *)
let turns =
  let about axis angle = { axis; angle; shift = (1., -2., 3.) } in
  [
    ("none", about (0., 0., 1.) 0.);
    ("small", about (1., 2., 3.) 1e-9);
    ("half around x", about (1., 0., 0.) pi);
    ("half around y", about (0., 1., 0.) pi);
    ("half around z", about (0., 0., 1.) pi);
    ("half around -z", about (0., 0., -1.) pi);
    ("near half around x", about (1., 0.1, 0.2) 3.1);
    ("near half around y", about (0.1, -1., 0.2) 3.1);
    ("near half around z", about (0.1, 0.2, 1.) (-3.1));
    ("half around the diagonal of xy", about (1., 1., 0.) pi);
    ("a third around the diagonal", about (1., 1., 1.) (2. *. pi /. 3.));
    ("a quarter", about (0., 0., 1.) (pi /. 2.));
  ]

let matrices =
  [
    test "to_matrix" (fun () ->
        let shift = Motion.of_translation (tensor [ 1.; 2.; 3. ]) in
        let turn = Motion.of_quaternion_wxyz (tensor [ 1.; 0.; 0.; 1. ]) in
        check 1e-15
          [| 0.; -1.; 0.; 1.; 1.; 0.; 0.; 2.; 0.; 0.; 1.; 3.; 0.; 0.; 0.; 1. |]
          (Motion.to_matrix (Motion.chain [ shift; turn ])));
    prop "to_matrix agrees with the formula of a turn" rigid (fun m ->
        same 1e-13 (matrix m) (Motion.to_matrix (motion m)));
    cases "of_matrix, whichever number is the greatest" ~id:fst turns
      (fun (_, m) -> same_motion 1e-15 (motion m) (Motion.of_matrix (matrix m)));
    prop "of_matrix inverts to_matrix" rigid (fun m ->
        same_motion 1e-13 (motion m) (Motion.of_matrix (matrix m)));
    test "of_matrix does not read the last row" (fun () ->
        let m = Motion.of_translation (tensor [ 1.; 2.; 3. ]) in
        let a = Nx.set [ Nx.I 3 ] (Nx.full f64 [| 4 |] Float.nan) in
        check 0. (floats m) (Motion.of_matrix (a (Motion.to_matrix m))));
    prop "a chain's matrix is the product of the matrices"
      (Gen.pair rigid rigid) (fun (a, b) ->
        same 1e-12
          (Nx.matmul (matrix a) (matrix b))
          (Motion.to_matrix (Motion.chain [ motion a; motion b ])));
    test "derivatives are finite for every turn" (fun () ->
        List.iter
          (fun (name, m) ->
            finite name (Rune.jacrev' Motion.of_matrix (matrix m)))
          turns);
  ]

(* Composing *)

let composing =
  let identity = Motion.of_translation (tensor [ 0.; 0.; 0. ]) in
  [
    test "a chain moves by its last motion first" (fun () ->
        let turn = Motion.of_quaternion_wxyz (tensor [ 1.; 0.; 0.; 1. ]) in
        let shift = Motion.of_translation (tensor [ 1.; 0.; 0. ]) in
        let p = tensor [ 1.; 0.; 0. ] in
        check 1e-15 [| 1.; 1.; 0. |]
          (Point.move (Motion.chain [ shift; turn ]) p);
        check 1e-15 [| 0.; 2.; 0. |]
          (Point.move (Motion.chain [ turn; shift ]) p));
    prop "a chain of three" (Gen.triple rigid rigid rigid) (fun (a, b, c) ->
        let a = motion a and b = motion b and c = motion c in
        let abc = Motion.chain [ a; b; c ] in
        same 1e-13 abc (Motion.chain [ Motion.chain [ a; b ]; c ]);
        same 1e-13 abc (Motion.chain [ a; Motion.chain [ b; c ] ]);
        same 0. a (Motion.chain [ a ]));
    prop "inverse undoes" rigid (fun m ->
        let m = motion m in
        same 1e-13 identity (Motion.chain [ m; Motion.inverse m ]);
        same 1e-13 identity (Motion.chain [ Motion.inverse m; m ]));
    test "the empty chain raises" (fun () ->
        raises_match (Exn.invalid_arg ~sub:"Hvel.Motion.chain: ") (fun () ->
            Motion.chain ([] : (Nx.float64_elt, Nx.host) motion list)));
  ]

(* The exponential *)

(* The matrix of the motion after following a twist, by the power series of the
   matrix whose product with [(x, 1)] is [(ω × x + v, 0)]. *)
let followed ((a, b, c), (x, y, z)) =
  let rate =
    Nx.create f64 [| 4; 4 |]
      [| 0.; -.c; b; x; c; 0.; -.a; y; -.b; a; 0.; z; 0.; 0.; 0.; 0. |]
  in
  let rec go n term sum =
    if n > 80 then sum
    else
      let term = Nx.div_s (Nx.matmul term rate) (Float.of_int n) in
      go (n + 1) term (Nx.add sum term)
  in
  go 1 (Nx.eye f64 4) (Nx.eye f64 4)

let twist (w, v) = tensor (list w @ list v)

(* Angles on both sides of the ends of the series, which are at 0.4472 for [exp]
   and 0.4510 for [log], and near half a turn. *)
let angles =
  [
    0.;
    1e-9;
    1e-4;
    1e-2;
    0.44;
    0.448;
    0.4509;
    0.4511;
    1.;
    2.;
    3.;
    pi -. 1e-3;
    pi -. 1e-7;
  ]

let shifts = [ ("no shift", (0., 0., 0.)); ("a shift", (0.3, 1., -2.)) ]

let twists =
  let turned angle (name, v) =
    (Printf.sprintf "%.9g, %s" angle name, (angle *: unit (1., -2., 0.5), v))
  in
  List.concat_map (fun angle -> List.map (turned angle) shifts) angles

let short_twist =
  Gen.(
    map
      (fun (axis, angle, v) -> (angle *: Space.unit axis, v))
      (triple direction
         (one_of [ float_range 0. 0.45; float_range 0.45 3.1 ])
         place))

let exponential =
  [
    test "the zero twist moves nothing" (fun () ->
        check 0.
          [| 1.; 0.; 0.; 0.; 0.; 0.; 0.; 0. |]
          (Motion.exp (Nx.zeros f64 [| 6 |])));
    cases "a turn is exp of the angle times the line, with its derivatives"
      ~id:string_of_float
      [ 0.; 1e-9; -1e-3; 0.1; 1.; pi; -4.; 2. *. pi; 7.; 40. ]
      (fun angle ->
        (* By the angle, a point of the line and its direction. *)
        let x = tensor [ angle; 1.; -2.; 0.5; 0.3; 2.; -1. ] in
        let part i j = Nx.slice [ Nx.R (i, j) ] in
        let angle x = Nx.slice [ Nx.I 0 ] x and direction = part 4 7 in
        let line x = Line.make ~point:(part 1 4 x) ~direction:(direction x) in
        let centered x =
          Line.make
            ~point:(Nx.zeros_like (direction x))
            ~direction:(direction x)
        in
        let exp line x = Motion.exp (Nx.mul (line x) (angle x)) in
        let agree msg f g =
          let first f = Rune.jacfwd' f in
          same ~msg 1e-13 (g x) (f x);
          same ~msg:(msg ^ ", first") 1e-12 (first g x) (first f x);
          same ~msg:(msg ^ ", second") 1e-11
            (first (first g) x)
            (first (first f) x)
        in
        agree "around"
          (fun x -> Motion.around (line x) ~angle:(angle x))
          (exp line);
        agree "of_axis_angle"
          (fun x -> Motion.of_axis_angle ~axis:(direction x) ~angle:(angle x))
          (exp centered));
    test "a velocity alone shifts by it" (fun () ->
        let v = tensor [ 1.; -2.; 3. ] in
        same 0. (Motion.of_translation v)
          (Motion.exp (tensor [ 0.; 0.; 0.; 1.; -2.; 3. ])));
    prop "exp follows the twist"
      Gen.(
        pair
          (map
             (fun (d, a) -> a *: Space.unit d)
             (pair direction (float_range 0. 9.)))
          place)
      (fun v ->
        same 1e-10 (followed v) (Motion.to_matrix (Motion.exp (twist v))));
    cases "log inverts exp" ~id:fst twists (fun (_, v) ->
        let m = Motion.exp (twist v) in
        same 1e-13 (twist v) (Motion.log m);
        same ~msg:"-m" 1e-13 (twist v) (Motion.log (Nx.neg m)));
    prop "log inverts exp, drawn" short_twist (fun ((w, _) as v) ->
        cover ~share:0.2 "in the series' range" (length w < 0.45);
        cover ~share:0.2 "outside it" (length w > 0.46);
        same 1e-10 (twist v) (Motion.log (Motion.exp (twist v))));
    prop "exp inverts log, and log turns by at most half a turn" rigid (fun m ->
        cover "m, with a positive first number" (cos (m.angle /. 2.) > 0.);
        cover "m, with a negative first number" (cos (m.angle /. 2.) < 0.);
        let v = Motion.log (motion m) in
        at_most float_exact ~than:(pi +. 1e-12)
          (Nx.item [] (Vector.length (Twist.angular v)));
        same_motion 1e-10 (motion m) (Motion.exp v));
    test "half a turn, of m and of -m" (fun () ->
        let v = Nx.mul_s along_z pi in
        (* It takes the origin to (2, 0, 0). *)
        let exact = tensor [ 0.; 0.; 0.; 1.; 0.; 0.; -1.; 0. ] in
        List.iter
          (fun (msg, m) ->
            let l = Motion.log m in
            let sign = if Nx.item [ 2 ] l < 0. then -1. else 1. in
            same ~msg 1e-15 v (Nx.mul_s l sign);
            same_motion ~msg 1e-15 m (Motion.exp l);
            finite msg (Rune.jacrev' Motion.log m))
          [
            ("exact", exact);
            ("its opposite", Nx.neg exact);
            ("rounded", Motion.around along_z ~angle:(scalar pi));
            ("the other way", Motion.around along_z ~angle:(scalar (-.pi)));
          ]);
  ]

(* Derivatives *)

(* Where [f] is the identity, its Jacobian is the identity and its second
   derivatives are zero. *)
let derivatives =
  let back v = Motion.log (Motion.exp v) in
  let second = Rune.jacfwd' (Rune.jacrev' back) in
  [
    cases "the derivative of log is the inverse of exp's" ~id:fst twists
      (fun (_, v) -> same 1e-14 (Nx.eye f64 6) (Rune.jacrev' back (twist v)));
    cases "second derivatives of log" ~id:fst twists (fun (_, v) ->
        check 3e-14 (Array.make 216 0.) (second (twist v)));
    cases "log's float32 derivative is right to its rounding" ~id:fst twists
      (fun (_, v) ->
        let m = Motion.exp (twist v) in
        same 1e-6
          (Rune.jacrev' Motion.log m)
          (Rune.jacrev' Motion.log (Nx.cast Nx.float32 m)));
  ]

(* Interpolation *)

let interpolation =
  [
    prop "interpolate runs from a to b" (Gen.pair rigid rigid) (fun (a, b) ->
        let a = motion a and b = motion b in
        same_motion 1e-12 a (Motion.interpolate a b (scalar 0.));
        same_motion 1e-10 b (Motion.interpolate a b (scalar 1.)));
    test "it turns around one line at a constant rate" (fun () ->
        let start =
          motion { axis = (1., 2., 3.); angle = 1.; shift = (4., 5., 6.) }
        in
        let after angle =
          Motion.chain [ start; Motion.around along_z ~angle:(scalar angle) ]
        in
        same_motion 1e-14 (after 0.6)
          (Motion.interpolate start (after 2.) (scalar 0.3)));
    test "it goes the short way around" (fun () ->
        let after angle = Motion.around along_z ~angle:(scalar angle) in
        same_motion 1e-15 (after (-0.5))
          (Motion.interpolate (after 0.)
             (after ((2. *. pi) -. 1.))
             (scalar 0.5)));
    test "half a turn apart, it takes one of the two ways" (fun () ->
        let after angle = Motion.around along_z ~angle:(scalar angle) in
        let m = Motion.interpolate (after 0.) (after pi) (scalar 0.5) in
        let p = Point.move m (tensor [ 0.; 0.; 0. ]) in
        check 1e-15 [| 1.; 1.; 0. |] (Nx.abs p));
  ]

(* Free numbers *)

let free = Gen.array ~size:(Gen.constant 8) (Gen.float_range (-2.) 2.)

let normalizing =
  let quaternions m = Nx.split_at ~axis:(-1) [ 4 ] m in
  let numbers xs = Nx.create f64 [| 8 |] xs in
  let nonzero xs = assume (Float.abs xs.(0) +. Float.abs xs.(1) > 0.2) in
  [
    prop "normalize restores both equations" free (fun xs ->
        nonzero xs;
        let m = Motion.normalize (numbers xs) in
        let square x = Nx.vecdot x x in
        match quaternions m with
        | [ q; d ] ->
            check 1e-14 [| 1. |] (square q);
            check 1e-13 [| 0. |] (Nx.vecdot q d)
        | _ -> fail "two quaternions");
    prop "it leaves a motion, and any multiple of one" rigid (fun m ->
        let m = motion m in
        same 1e-14 m (Motion.normalize m);
        same 1e-14 m (Motion.normalize (Nx.mul_s m 7.));
        same 1e-14 (Nx.neg m) (Motion.normalize (Nx.mul_s m (-0.1))));
    prop "it commutes with chain" (Gen.triple rigid free rigid)
      (fun (a, xs, b) ->
        nonzero xs;
        let a = motion a and b = motion b and x = numbers xs in
        same 1e-11
          (Motion.chain [ a; Motion.normalize x; b ])
          (Motion.normalize (Motion.chain [ a; x; b ])));
    test "a point and a line through it move apart by free numbers alone"
      (fun () ->
        let raw = tensor [ 1.1; 0.2; -0.3; 0.4; 0.5; 0.1; 0.2; -0.6 ] in
        let p = tensor [ 1.; 2.; 3. ] in
        let l = Line.make ~point:p ~direction:(tensor [ 1.; 1.; 0. ]) in
        let gap m =
          Nx.item []
            (Line.distance (Line.normalize (Line.move m l)) (Point.move m p))
        in
        greater float_exact ~than:0.1 (gap raw);
        at_most float_exact ~than:1e-14 (gap (Motion.normalize raw)));
    test "it is NaN where the first four numbers are zero" (fun () ->
        nan_all (Motion.normalize (tensor [ 0.; 0.; 0.; 0.; 1.; 2.; 3.; 4. ])));
    test "a last layer of zeros, with 1 added, starts at the identity"
      (fun () ->
        let input = tensor [ 0.3; -1.2; 0.8 ] in
        let one = tensor [ 1.; 0.; 0.; 0.; 0.; 0.; 0.; 0. ] in
        let pose weights =
          Motion.normalize (Nx.add (Nx.matmul weights input) one)
        in
        let zeros = Nx.zeros f64 [| 8; 3 |] in
        check 0. [| 1.; 0.; 0.; 0.; 0.; 0.; 0.; 0. |] (pose zeros);
        (* It learns to shift and turn the point (1, 0, 0) to (0, 2, 0). *)
        let loss weights =
          let p = Point.move (pose weights) (tensor [ 1.; 0.; 0. ]) in
          Nx.square (Point.distance p (tensor [ 0.; 2.; 0. ]))
        in
        let gradient = Rune.grad' loss zeros in
        finite "gradient" gradient;
        less float_exact
          ~than:(Nx.item [] (loss zeros))
          (Nx.item [] (loss (Nx.mul_s gradient (-0.01)))));
  ]

(* Reading *)

let reading =
  [
    prop "translation is where the origin goes" rigid (fun m ->
        same 1e-14 (of_v m.shift) (Motion.translation (motion m)));
    prop "to_quaternion_wxyz is the first quaternion" rigid (fun m ->
        let m = { m with shift = (0., 0., 0.) } in
        let q = Motion.to_quaternion_wxyz (motion m) in
        equal (Windtrap.array int) [| 4 |] (Nx.shape q);
        same 1e-15 (motion m) (Motion.of_quaternion_wxyz q));
    prop "scale_translation keeps rotation and distributes over chain"
      (Gen.triple rigid rigid (Gen.float_range 0.2 5.))
      (fun (a, b, f) ->
        let ma = motion a and mb = motion b and s = scalar f in
        let sa = Motion.scale_translation ma s in
        let sb = Motion.scale_translation mb s in
        same 1e-13 (Motion.to_quaternion_wxyz ma) (Motion.to_quaternion_wxyz sa);
        same 1e-13 (of_v (f *: a.shift)) (Motion.translation sa);
        same 1e-12
          (Motion.scale_translation (Motion.chain [ ma; mb ]) s)
          (Motion.chain [ sa; sb ]));
  ]

let () =
  exit
    (run "hvel motion"
       [
         group "building" building;
         group "matrices" matrices;
         group "composing" composing;
         group "exp and log" exponential;
         group "derivatives" derivatives;
         group "interpolate" interpolation;
         group "normalize" normalizing;
         group "reading" reading;
       ])
