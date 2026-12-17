(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Rune.switch and Rune.cond: the taken branch alone computes, under forward
   mode, reverse mode, maps and jit, against the branch run as OCaml code. *)

open Windtrap
module T = Nx.Ptree
module Total = Rune.Total

let f64 = Nx.float64
let vec xs = Nx.create f64 [| Array.length xs |] xs
let scalar x = Nx.scalar f64 x
let invalid ~sub f = raises_match (Exn.invalid_arg ~sub) f

(* Floats equal within a relative [1e-12], NaN equal to NaN. *)
let close =
  let same a b =
    Float.equal a b
    || (Float.is_nan a && Float.is_nan b)
    || Float.abs (a -. b) <= 1e-12 *. Float.max 1. (Float.abs a)
  in
  Testable.make ~pp:Nx.pp ~equal:(fun x y ->
      Nx.shape x = Nx.shape y
      && Array.for_all2 same
           (Nx.to_array (Nx.cast f64 x))
           (Nx.to_array (Nx.cast f64 y)))

(* A piecewise function: [log x] above zero, [x] elsewhere, written with a
   branch, and the same written as OCaml code on the value. *)
let piecewise x =
  Rune.cond' (Nx.greater_s x 0.) (fun () -> Nx.log x) (fun () -> Nx.mul_s x 1.)

let written x = if Nx.item [] x > 0. then Nx.log x else Nx.mul_s x 1.
let written' x = if Nx.item [] x > 0. then Nx.recip x else Nx.ones_like x
let points = [ -2.; -0.; 0.; 1e-300; 0.5; 3. ]

(* Each mode of applying a function of a 0-d value. *)
let modes : (string * ((_ -> _) -> _ -> _)) list =
  [
    ("eager", fun f x -> f x);
    ("jit", fun f x -> Rune.jit' f x);
    ( "in a scan's step",
      fun f x ->
        fst
          (Rune.scan' ~init:(Nx.zeros_like x)
             (fun _ r -> (f r, r))
             (Nx.reshape [| 1 |] x)) );
  ]

let test_values () =
  Rune_support.Compiled.here ();
  List.iter
    (fun (mode, apply) ->
      List.iter
        (fun p ->
          let x = scalar p in
          equal
            ~msg:(Printf.sprintf "%s at %g" mode p)
            close (written x) (apply piecewise x))
        points)
    modes

let test_switch () =
  let branches x =
    [
      (fun () -> Nx.mul_s x 2.); (fun () -> Nx.add_s x 1.); (fun () -> Nx.neg x);
    ]
  in
  let x = vec [| 1.; 2. |] in
  List.iteri
    (fun k expected ->
      equal ~msg:(string_of_int k) close expected
        (Rune.switch T.tensor
           (Nx.scalar Nx.int32 (Int32.of_int k))
           (branches x)))
    [ vec [| 2.; 4. |]; vec [| 2.; 3. |]; vec [| -1.; -2. |] ]

let test_derivatives () =
  Rune_support.Compiled.here ();
  List.iter
    (fun (mode, apply) ->
      List.iter
        (fun p ->
          let x = scalar p in
          let msg = Printf.sprintf "%s at %g" mode p in
          equal ~msg:("grad " ^ msg) close (written' x)
            (apply (Rune.grad' piecewise) x);
          equal ~msg:("jvp " ^ msg) close (written' x)
            (apply (fun x -> snd (Rune.jvp' piecewise x (Nx.ones_like x))) x);
          equal ~msg:("grad of " ^ msg) close (written' x)
            (Rune.grad' (fun x -> apply piecewise x) x))
        points)
    modes

(* The untaken branch computes nothing: no NaN reaches the derivative, no check
   fails, no addition counts. *)
let test_untaken () =
  Rune_support.Compiled.here ();
  let zero = scalar 0. in
  equal ~msg:"where's NaN" close (scalar Float.nan)
    (Rune.grad'
       (fun x -> Nx.where (Nx.greater_s x 0.) (Nx.log x) (Nx.mul_s x 1.))
       zero);
  equal ~msg:"cond's" close (scalar 1.) (Rune.grad' piecewise zero);
  let x = scalar (-1.) in
  let t = Total.make () in
  let counted x =
    Rune.cond' (Nx.greater_s x 0.)
      (fun () ->
        Total.add t (scalar 1.);
        Nx.check T.tensor (Nx.greater_s x 0.) x (fun _ _ -> Exit);
        x)
      (fun () -> Nx.neg x)
  in
  List.iter
    (fun (mode, apply) ->
      let y, n =
        Total.collect t ~init:(scalar 0.) (fun () -> apply counted x)
      in
      equal ~msg:(mode ^ " value") close (scalar 1.) y;
      equal ~msg:(mode ^ " additions") close (scalar 0.) n;
      let _, n =
        Total.collect t ~init:(scalar 0.) (fun () -> apply counted (scalar 2.))
      in
      equal ~msg:(mode ^ " taken additions") close (scalar 1.) n)
    modes

let test_traced_once () =
  let runs = ref 0 in
  let f x =
    Rune.cond' (Nx.greater_s x 0.)
      (fun () ->
        incr runs;
        x)
      (fun () ->
        incr runs;
        Nx.neg x)
  in
  ignore (f (scalar 1.));
  equal int 2 !runs

let test_reads () =
  invalid ~sub:"Nx.item: the value is traced by Rune.cond'" (fun () ->
      Rune.cond' (Nx.scalar Nx.bool true)
        (fun () ->
          if Nx.item [] (Nx.ones f64 [||]) > 0. then scalar 1. else scalar 2.)
        (fun () -> scalar 0.))

let test_refusals () =
  invalid ~sub:"Rune.switch: no branches" (fun () ->
      Rune.switch T.tensor (Nx.scalar Nx.int32 0l) []);
  invalid ~sub:"Rune.switch: index 3 outside 0 .. 1" (fun () ->
      Rune.switch T.tensor (Nx.scalar Nx.int32 3l)
        [ (fun () -> scalar 0.); (fun () -> scalar 1.) ]);
  raises
    (Invalid_argument
       "Rune.switch: the root: shape [3] in branch 1, [2] in branch 0")
    (fun () ->
      Rune.switch T.tensor (Nx.scalar Nx.int32 0l)
        [ (fun () -> vec [| 1.; 2. |]); (fun () -> vec [| 1.; 2.; 3. |]) ]);
  invalid ~sub:"Rune.switch" (fun () ->
      Rune.switch (T.list T.tensor) (Nx.scalar Nx.int32 0l)
        [ (fun () -> [ scalar 1. ]); (fun () -> [ scalar 1.; scalar 2. ]) ]);
  (* Inside an iterate whose lanes stop apart, a held lane computes its donor's
     index: the error names the lane that runs. *)
  invalid ~sub:"Rune.switch: index 2 outside 0 .. 1, in lane 1" (fun () ->
      Rune.vmap'
        (Rune.iterate' ~max:3
           ~until:(fun x -> Nx.greater_equal_s x 1.)
           (fun x ->
             Rune.switch T.tensor
               (Nx.cast Nx.int32 (Nx.add_s x 2.))
               [ (fun () -> Nx.add_s x 1.); (fun () -> Nx.add_s x 1.) ]))
        (vec [| 1.; 0. |]))

(* Maps: each lane takes its own branch, and its derivatives are that
   branch's. *)
let lanes = vec [| -2.; 0.5; -0.; 3.; 1e-300 |]

let per_lane f xs =
  Nx.stack (List.init (Nx.dim 0 xs) (fun i -> f (Nx.get [ i ] xs)))

let test_maps () =
  Rune_support.Compiled.here ();
  equal ~msg:"vmap" close (per_lane written lanes) (Rune.vmap' piecewise lanes);
  equal ~msg:"vmap of grad" close (per_lane written' lanes)
    (Rune.vmap' (Rune.grad' piecewise) lanes);
  equal ~msg:"grad of vmap" close (per_lane written' lanes)
    (Rune.grad' (fun xs -> Nx.sum (Rune.vmap' piecewise xs)) lanes);
  equal ~msg:"jit of vmap" close (per_lane written lanes)
    (Rune.jit' (Rune.vmap' piecewise) lanes);
  equal ~msg:"jit of grad of vmap" close (per_lane written' lanes)
    (Rune.jit' (Rune.grad' (fun xs -> Nx.sum (Rune.vmap' piecewise xs))) lanes);
  equal ~msg:"no lane" close (Nx.zeros f64 [| 0 |])
    (Rune.vmap' piecewise (Nx.zeros f64 [| 0 |]));
  (* A shared index: every lane takes one branch. *)
  let shared p xs =
    Rune.vmap' (fun x -> Rune.cond' p (fun () -> Nx.log x) (fun () -> x)) xs
  in
  equal ~msg:"shared" close
    (Nx.log (vec [| 1.; 2. |]))
    (shared (Nx.scalar Nx.bool true) (vec [| 1.; 2. |]))

let test_lane_masks () =
  let t = Total.make () in
  let f x =
    Rune.cond' (Nx.greater_s x 0.)
      (fun () ->
        Total.add t (scalar 1.);
        Nx.check T.tensor (Nx.greater_s x 0.) x (fun _ _ -> Exit);
        Nx.log x)
      (fun () -> x)
  in
  (* The lanes' additions lie where the lanes do: so does the running value. *)
  let zero = Nx.mul_s (Nx.sum lanes) 0. in
  let y, n = Total.collect t ~init:zero (fun () -> Rune.vmap' f lanes) in
  equal ~msg:"value" close (per_lane written lanes) y;
  equal ~msg:"additions" close (scalar 3.) n;
  let _, n =
    Total.collect t ~init:zero (fun () -> Rune.vmap' f (vec [| -1.; -2. |]))
  in
  equal ~msg:"no lane takes it" close (scalar 0.) n;
  invalid ~sub:"Rune.switch: index 2 outside 0 .. 1, in lane 1" (fun () ->
      Rune.vmap'
        (fun k ->
          Rune.switch T.tensor (Nx.cast Nx.int32 k)
            [ (fun () -> scalar 0.); (fun () -> scalar 1.) ])
        (vec [| 0.; 2.; 1. |]))

(* Lanes, each with a value and a branch among three: a map of the switch and
   its derivatives are each lane's own branch's, by every route. *)
let lane_cases =
  Gen.(
    map
      (fun l ->
        (vec (Array.of_list (List.map fst l)), Array.of_list (List.map snd l)))
      (list ~size:(int_range 0 5) (pair (float_range (-2.) 2.) (int_range 0 2))))

let three x k =
  Rune.switch T.tensor k
    [
      (fun () -> Nx.sin x);
      (fun () -> Nx.mul x x);
      (fun () -> Nx.exp (Nx.neg x));
    ]

let derivative x k =
  match k with
  | 0 -> Nx.cos x
  | 1 -> Nx.mul_s x 2.
  | _ -> Nx.neg (Nx.exp (Nx.neg x))

let mapped f = Rune.vmap Nx.Ptree.(tensor @-> tensor @-> returns tensor) f

(* One jit of the map for every case: it compiles once per number of lanes. *)
let jit_mapped =
  lazy (Rune.jit Nx.Ptree.(tensor @-> tensor @-> returns tensor) (mapped three))

(* No lane, which a case draws one time in six, and three lanes each taking
   another branch. *)
let lane_examples =
  [ (vec [||], [||]); (vec [| 0.5; -1.; 1.5 |], [| 0; 1; 2 |]) ]

let law_lanes (xs, ks) =
  Rune_support.Compiled.here ();
  let n = Array.length ks in
  cover "no lane" (n = 0);
  cover "lanes taking different branches"
    (Array.exists (fun k -> k <> ks.(0)) ks);
  let idx = Nx.create Nx.int32 [| n |] (Array.map Int32.of_int ks) in
  let each f =
    if n = 0 then Nx.zeros f64 [| 0 |]
    else Nx.stack (List.init n (fun j -> f (Nx.get [ j ] xs) ks.(j)))
  in
  let value x k = three x (Nx.scalar Nx.int32 (Int32.of_int k)) in
  begin
    equal ~msg:"vmap" close (each value) (mapped three xs idx);
    equal ~msg:"jit of vmap" close (each value) (Lazy.force jit_mapped xs idx);
    equal ~msg:"grad of vmap" close (each derivative)
      (Rune.grad' (fun xs -> Nx.sum (mapped three xs idx)) xs);
    equal ~msg:"vmap of grad" close (each derivative)
      (mapped (fun x k -> Rune.grad' (fun x -> three x k) x) xs idx);
    equal ~msg:"jvp of vmap" close (each derivative)
      (snd (Rune.jvp' (fun xs -> mapped three xs idx) xs (Nx.ones_like xs)))
  end

(* A lane's gradient is its own branch's, sign of zero included: lane 0's branch
   multiplies by [-0.], giving [-0.]; lane 1's reads nothing of [x], giving
   [+0.], whatever lane 0's branch gives there. *)
let test_lane_zeros () =
  Rune_support.Compiled.here ();
  let f x k =
    Rune.switch T.tensor k
      [ (fun () -> Nx.mul_s x (-0.)); (fun () -> Nx.ones_like x) ]
  in
  let xs = vec [| 2.; 3. |] and idx = Nx.create Nx.int32 [| 2 |] [| 0l; 1l |] in
  let s = T.(tensor @-> tensor @-> returns tensor) in
  let grad_vmap xs = Rune.grad' (fun xs -> Nx.sum (Rune.vmap s f xs idx)) xs in
  let codes x = Array.map Int64.bits_of_float (Nx.to_array x) in
  let expected = codes (vec [| -0.; 0. |]) in
  equal ~msg:"grad of vmap" (array int64) expected (codes (grad_vmap xs));
  equal ~msg:"vmap of grad" (array int64) expected
    (codes (Rune.vmap s (fun x k -> Rune.grad' (fun x -> f x k) x) xs idx));
  equal ~msg:"jit of grad of vmap" (array int64) expected
    (codes (Rune.jit' grad_vmap xs))

(* The traced per-lane path: under jit and in a scan's step, each lane's branch,
   its additions and its checks. *)
let test_traced_lanes () =
  Rune_support.Compiled.here ();
  let t = Total.make () in
  let f x =
    Rune.cond' (Nx.greater_s x 0.)
      (fun () ->
        Total.add t (scalar 1.);
        Nx.check T.tensor (Nx.greater_s x 0.) x (fun _ _ -> Exit);
        Nx.log x)
      (fun () -> x)
  in
  let zero = Nx.mul_s (Nx.sum lanes) 0. in
  let y, n =
    Total.collect t ~init:zero (fun () -> Rune.jit' (Rune.vmap' f) lanes)
  in
  equal ~msg:"jit value" close (per_lane written lanes) y;
  equal ~msg:"jit additions" close (scalar 3.) n;
  let stepped =
    fst
      (Rune.scan' ~init:(Nx.zeros_like lanes)
         (fun _ r -> (Rune.vmap' f (Nx.add lanes r), r))
         (Nx.zeros f64 [| 1 |]))
  in
  equal ~msg:"in a step" close (per_lane written lanes) stepped;
  invalid ~sub:"Rune.switch: index 2 outside 0 .. 1, in lane 1" (fun () ->
      Rune.jit'
        (Rune.vmap' (fun k ->
             Rune.switch T.tensor (Nx.cast Nx.int32 k)
               [ (fun () -> scalar 0.); (fun () -> scalar 1.) ]))
        (vec [| 0.; 2.; 1. |]))

let test_out_of_range () =
  Rune_support.Compiled.here ();
  let pick k =
    Rune.switch T.tensor k [ (fun () -> scalar 0.); (fun () -> scalar 1.) ]
  in
  invalid ~sub:"Rune.switch: index -1 outside 0 .. 1" (fun () ->
      pick (Nx.scalar Nx.int32 (-1l)));
  invalid ~sub:"Rune.switch: index 2 outside 0 .. 1" (fun () ->
      Rune.jit' (fun x -> Nx.add x (pick (Nx.cast Nx.int32 x))) (scalar 2.));
  invalid ~sub:"Rune.switch: index 2 outside 0 .. 1" (fun () ->
      Rune.scan' ~init:(scalar 0.)
        (fun c r -> (Nx.add c (pick (Nx.cast Nx.int32 r)), c))
        (vec [| 1.; 2. |]))

(* A switch per lane inside an iterate whose lanes stop apart, and an iterate
   inside a branch: each lane computes its own code. *)
let test_nested_masks () =
  let collatz x =
    Rune.iterate' ~max:200
      ~until:(fun x -> Nx.less_equal_s x 1.)
      (fun x ->
        Rune.cond'
          (Nx.equal_s (Nx.mod_s x 2.) 0.)
          (fun () -> Nx.div_s x 2.)
          (fun () -> Nx.add_s (Nx.mul_s x 3.) 1.))
      x
  in
  let xs = vec [| 1.; 6.; 7.; 27. |] in
  let written x =
    let rec go x =
      if x <= 1. then x
      else go (if Float.rem x 2. = 0. then x /. 2. else (3. *. x) +. 1.)
    in
    scalar (go (Nx.item [] x))
  in
  equal ~msg:"switch in iterate" close (per_lane written xs)
    (Rune.vmap' collatz xs);
  let halve x =
    Rune.cond' (Nx.greater_s x 1.)
      (fun () ->
        Rune.iterate' ~max:100
          ~until:(fun y -> Nx.less_equal_s y 1.)
          (fun y -> Nx.div_s y 2.)
          x)
      (fun () -> x)
  in
  let written x =
    let rec go y = if y <= 1. then y else go (y /. 2.) in
    scalar (go (Nx.item [] x))
  in
  equal ~msg:"iterate in switch" close (per_lane written xs)
    (Rune.vmap' halve xs)

(* An addition in a branch: its tangent is the taken branch's. *)
let test_total_derivatives () =
  Rune_support.Compiled.here ();
  let t = Total.make () in
  let f x =
    snd
      (Total.collect t ~init:(Nx.mul_s x 0.) (fun () ->
           Rune.cond' (Nx.greater_s x 0.)
             (fun () ->
               Total.add t (Nx.mul x x);
               x)
             (fun () ->
               Total.add t (Nx.mul_s x 3.);
               x)))
  in
  List.iter
    (fun (mode, apply) ->
      List.iter
        (fun (p, d) ->
          equal
            ~msg:(Printf.sprintf "%s at %g" mode p)
            close (scalar d)
            (apply (fun x -> snd (Rune.jvp' f x (Nx.ones_like x))) (scalar p)))
        [ (2., 4.); (-1., 3.) ])
    modes

let test_lanes_in_branch () =
  let a = Rune.axis () in
  let xs = vec [| -1.; 2.; -3.; 4. |] in
  equal ~msg:"lane index" close
    (vec [| 0.; 1.; 0.; 3. |])
    (Rune.vmap' ~axis:a
       (fun x ->
         Rune.cond' (Nx.greater_s x 0.)
           (fun () -> Nx.cast f64 (Rune.lane_index a x))
           (fun () -> Nx.mul_s x 0.))
       xs);
  invalid ~sub:"Rune.lanes: the lanes of the map are held apart" (fun () ->
      Rune.vmap' ~axis:a
        (fun x ->
          Rune.cond' (Nx.greater_s x 0.)
            (fun () -> Nx.sum (Rune.lanes a x))
            (fun () -> x))
        xs)

let test_stated () =
  equal ~msg:"NaN takes the else branch" close (scalar 0.)
    (Rune.cond'
       (Nx.greater_s (scalar Float.nan) 0.)
       (fun () -> scalar 1.)
       (fun () -> scalar 0.));
  invalid ~sub:"Rune.switch: the index has shape [2], not []" (fun () ->
      Rune.switch T.tensor (Nx.zeros Nx.int32 [| 2 |]) [ (fun () -> scalar 0.) ]);
  ()

(* rune.mli's examples: the safe logarithm, and where's idiom on its input. *)
let safe_log x =
  Rune.cond' (Nx.greater_s x 0.) (fun () -> Nx.log x) (fun () -> x)

let test_examples () =
  equal ~msg:"safe_log at -1" close (scalar 1.)
    (Rune.grad' safe_log (scalar (-1.)));
  equal ~msg:"safe_log at 2" close (scalar 0.5)
    (Rune.grad' safe_log (scalar 2.));
  let idiom x =
    let c = Nx.greater_s x 0. in
    Nx.where c (Nx.log (Nx.where c x (Rune.detach x))) x
  in
  equal ~msg:"where's idiom at 0" close (scalar 1.)
    (Rune.grad' idiom (scalar 0.))

(* Under jit a switch compiles with its program, a loop per branch, and
   computes eager's values: a branch's additions, checks and loops included. *)
let test_compiled () =
  Rune_support.Compiled.here ();
  let t = Total.make () in
  let counted x =
    Rune.cond' (Nx.greater_s x 0.)
      (fun () ->
        Total.add t (Nx.mul x x);
        Nx.check T.tensor (Nx.greater_s x 0.) x (fun _ _ -> Exit);
        Nx.log x)
      (fun () ->
        Total.add t (Nx.mul_s x 3.);
        Nx.neg x)
  in
  (* A total only one branch adds to. *)
  let one_sided x =
    Rune.cond' (Nx.greater_s x 0.)
      (fun () ->
        Total.add t (Nx.mul_s x 5.);
        x)
      (fun () -> Nx.neg x)
  in
  let collected f x = Total.collect t ~init:(scalar 0.) (fun () -> f x) in
  let collatz x =
    Rune.iterate' ~max:200
      ~until:(fun x -> Nx.less_equal_s x 1.)
      (fun x ->
        Rune.cond'
          (Nx.equal_s (Nx.mod_s x 2.) 0.)
          (fun () -> Nx.div_s x 2.)
          (fun () -> Nx.add_s (Nx.mul_s x 3.) 1.))
      x
  in
  let halve x =
    Rune.cond' (Nx.greater_s x 1.)
      (fun () ->
        Rune.iterate' ~max:100
          ~until:(fun y -> Nx.less_equal_s y 1.)
          (fun y -> Nx.div_s y 2.)
          x)
      (fun () -> x)
  in
  let index x = Nx.cast Nx.int32 (Nx.add_s x 1.) in
  let cases =
    [
      ("cond", piecewise, [ -1.; 0.; 2. ]);
      ("switch", (fun x -> three x (index x)), [ -1.; 0.; 1. ]);
      ("grad", Rune.grad' piecewise, [ -1.; 2. ]);
      ("jvp", (fun x -> snd (Rune.jvp' counted x (Nx.ones_like x))), [ -1.; 2. ]);
      ("in an iterate", collatz, [ 1.; 6.; 27. ]);
      ("an iterate in a branch", halve, [ 0.5; 40. ]);
      ( "a scan over constants in a branch",
        (fun x ->
          Rune.cond' (Nx.greater_s x 0.)
            (fun () ->
              Nx.add x
                (fst
                   (Rune.scan' ~init:(Nx.scalar f64 0.5)
                      (fun c r -> (Nx.add (Nx.mul_s c 2.) r, c))
                      (vec [| 1.; 2.; 3. |]))))
            (fun () -> Nx.neg x)),
        [ -1.; 2. ] );
      ( "one branch",
        (fun x -> Rune.switch T.tensor (index x) [ (fun () -> Nx.sin x) ]),
        [ -1. ] );
      ( "an empty result",
        (fun x ->
          let y, e =
            Rune.cond
              T.(pair tensor tensor)
              (Nx.greater_s x 0.)
              (fun () -> (Nx.mul_s x 2., Nx.zeros f64 [| 0 |]))
              (fun () -> (Nx.neg x, Nx.ones f64 [| 0 |]))
          in
          Nx.add y (Nx.sum e)),
        [ -1.; 2. ] );
    ]
  in
  List.iter
    (fun (msg, f, points) ->
      List.iter
        (fun p ->
          let x = scalar p in
          let msg = Printf.sprintf "%s at %g" msg p in
          let before = Rune.evaluations () in
          let y = Rune.jit' f x in
          Rune_support.Compiled.here ();
          equal ~msg:(msg ^ ": compiled") int 0 (Rune.evaluations () - before);
          equal ~msg close (f x) y)
        points)
    cases;
  List.iter
    (fun p ->
      let x = scalar p in
      let msg = Printf.sprintf "additions at %g" p in
      let before = Rune.evaluations () in
      List.iter
        (fun f ->
          let y, n = collected (Rune.jit' f) x in
          Rune_support.Compiled.here ();
          equal ~msg:(msg ^ ": compiled") int 0 (Rune.evaluations () - before);
          let y', n' = collected f x in
          equal ~msg close y' y;
          equal ~msg close n' n)
        [ counted; one_sided ])
    [ -1.; 2. ];
  (* A check failing in the taken branch raises, and one made before the
     switch raises before its index's range. *)
  let checked x =
    Rune.cond' (Nx.greater_s x 0.)
      (fun () ->
        Nx.check T.tensor (Nx.less_s x 5.) x (fun _ _ -> Exit);
        x)
      (fun () -> Nx.neg x)
  in
  let before = Rune.evaluations () in
  raises Exit (fun () -> Rune.jit' checked (scalar 10.));
  equal ~msg:"checked" close (scalar 3.) (Rune.jit' checked (scalar 3.));
  raises Exit (fun () ->
      Rune.jit'
        (fun x ->
          Nx.check T.tensor (Nx.less_s x 5.) x (fun _ _ -> Exit);
          three x (index x))
        (scalar 10.));
  (* A loop whose results go unread still fails as eagerly. *)
  let unread x =
    Rune.cond' (Nx.greater_s x 0.)
      (fun () ->
        ignore
          (Rune.iterate' ~max:3
             ~until:(fun y -> Nx.less_equal_s y 0.)
             (fun y -> Nx.add_s y 1.)
             x);
        x)
      (fun () -> Nx.neg x)
  in
  let max3 = "until is still false after max = 3 steps" in
  invalid ~sub:max3 (fun () -> unread (scalar 5.));
  invalid ~sub:max3 (fun () -> Rune.jit' unread (scalar 5.));
  Rune_support.Compiled.here ();
  equal ~msg:"checks: compiled" int 0 (Rune.evaluations () - before);
  let before = Rune.evaluations () in
  invalid ~sub:"Rune.switch: index 3 outside 0 .. 2" (fun () ->
      Rune.jit' (fun x -> three x (index x)) (scalar 2.));
  invalid ~sub:"Rune.switch: index -1 outside 0 .. 2" (fun () ->
      Rune.jit' (fun x -> three x (index x)) (scalar (-2.)));
  Rune_support.Compiled.here ();
  equal ~msg:"out of range: compiled" int 0 (Rune.evaluations () - before);
  (* An untaken branch runs none of its work under jit: here a loop whose step
     adds to a total and checks what fails at every step, over a capture or over
     constants alone, the function's own arrays. *)
  let w = Nx.linspace f64 0. 1. 4 in
  let failing c =
    Total.add t (scalar 1.);
    Nx.check T.tensor (Nx.greater_s c 0.) c (fun _ _ -> Exit)
  in
  let looped init =
    fst
      (Rune.scan' ~init
         (fun c _ ->
           failing c;
           (Nx.sum (Nx.mul w c), c))
         (Nx.zeros f64 [| 3; 0 |]))
  in
  let over_capture x =
    Rune.cond' (Nx.greater_s x 0.) (fun () -> looped x) (fun () -> Nx.neg x)
  in
  let over_constants x =
    Rune.cond' (Nx.greater_s x 0.)
      (fun () -> Nx.add x (looped (Nx.scalar f64 0.)))
      (fun () -> Nx.neg x)
  in
  List.iter
    (fun (msg, f) ->
      let jitted = Rune.jit' f in
      let before = Rune.evaluations () in
      let y, n =
        Total.collect t ~init:(scalar 0.) (fun () -> jitted (scalar (-2.)))
      in
      equal ~msg close (scalar 2.) y;
      equal ~msg:(msg ^ ": additions") close (scalar 0.) n;
      Rune_support.Compiled.here ();
      equal ~msg:(msg ^ ": compiled") int 0 (Rune.evaluations () - before))
    [
      ("a loop over a capture", over_capture);
      ("a loop over constants", over_constants);
    ]

(* A switch's loops update its results in the storage of the loop before, so a
   branch adds no storage for them: switches of [k] branches, each returning a
   value of [a] and in the second one a value of [b], of [n] elements, differ in
   their footprints by less than one result a branch. A branch that carried its
   results into storage of its own would hold it beside the previous branch's
   while it copies them: at the second branch, one result more for the second
   switch than for the first. *)
let test_branch_storage () =
  Rune_support.Compiled.here ();
  let n = 4096 in
  let result = n * 8 in
  let a = Nx.linspace f64 1. 2. n and b = Nx.linspace f64 (-1.) 3. n in
  let i = Nx.scalar Nx.int32 0l in
  let first j = Nx.add_s a (Float.of_int j) in
  let second j = Nx.mul_s b (Float.of_int (j + 2)) in
  let on_host fp =
    List.fold_left
      (fun bytes (r, k) -> if Rig.equal r Rig.host then bytes + k else bytes)
      0 fp
  in
  let footprint s f = on_host (Rune.footprint T.(tensor @-> returns s) f i) in
  let one k =
    footprint T.tensor (fun i ->
        Rune.switch T.tensor i (List.init k (fun j () -> first j)))
  in
  let two k =
    footprint
      T.(pair tensor tensor)
      (fun i ->
        Rune.switch
          T.(pair tensor tensor)
          i
          (List.init k (fun j () -> (first j, second j))))
  in
  List.iter
    (fun k ->
      less int
        ~msg:(Printf.sprintf "branch %d" (k + 1))
        ~than:result
        (two (k + 1) - two k - (one (k + 1) - one k)))
    [ 1; 2; 3 ]

(* Laws

   A switch is its taken branch written out as OCaml code, at real and complex
   dtypes: its values bit for bit; with its index read at the call, its
   derivatives in either mode bit for bit; with its index traced, as in a remat,
   its derivatives but for the zeros rune.mli's Paths chosen by data states, so
   compared with zeros of either sign alike and where no such zero meets an
   infinite partial derivative. Under a map, each lane is its own branch, its
   index per lane or shared, with zeros of either sign alike; compiled, a switch
   computes eager's derivatives, where every function the branches apply is
   exact on the host. *)

module W = Rune_support.Witness

let c128 = Nx.complex128

type branch = Constant | Sine | Signed_zero | Logarithm | Square

let all_branches = [ Constant; Sine; Signed_zero; Logarithm; Square ]

let pp_branch ppf b =
  Format.pp_print_string ppf
    (match b with
    | Constant -> "constant"
    | Sine -> "sine"
    | Signed_zero -> "signed zero"
    | Logarithm -> "logarithm"
    | Square -> "square")

let pp_branches =
  Format.pp_print_list
    ~pp_sep:(fun ppf () -> Format.pp_print_string ppf "; ")
    pp_branch

let ints a = String.concat "; " (Array.to_list (Array.map string_of_int a))

(* Branch [b] of [x], two results that the branches compute from [x] in
   different combinations: [Constant] reads nothing of [x], [Signed_zero]'s
   first result has the derivative [-0.], and [Logarithm]'s first is NaN,
   infinite or of infinite derivative at its domain's edges. *)
let branch b x () =
  let zero = Nx.zeros_like x and one = Nx.ones_like x in
  match b with
  | Constant -> (one, zero)
  | Sine -> (Nx.sin x, x)
  | Signed_zero -> (Nx.mul x (Nx.neg zero), one)
  | Logarithm -> (Nx.log x, one)
  | Square -> (zero, Nx.mul x x)

(* Which of [b]'s two results depend on its operand. *)
let reads = function
  | Constant -> (false, false)
  | Sine -> (true, true)
  | Signed_zero | Logarithm -> (true, false)
  | Square -> (false, true)

let p2 () = T.(pair tensor tensor)
let index k = Nx.scalar Nx.int32 (Int32.of_int k)

(* How the switch reads its index: at the call, or traced, inside a remat, whose
   derivatives and map are its function's. *)
type route = Read | Traced

let switched route bs k x =
  let f k x = Rune.switch (p2 ()) k (List.map (fun b -> branch b x) bs) in
  match route with
  | Read -> f k x
  | Traced ->
      Rune.remat T.(tensor @-> tensor @-> returns (pair tensor tensor)) f k x

(* The sum of the real parts of both results, [re] taking a real part. *)
let objective re f x =
  let a, b = f x in
  Nx.add (Nx.sum (re a)) (Nx.sum (re b))

let codes2 (a, b) = (W.codes a, W.codes b)
let codes2_t = Testable.pair W.codes_t W.codes_t
let jvp_t = Testable.pair codes2_t codes2_t

(* How a derivative's zeros compare: bit for bit, or of either sign alike. *)
type zeros = Signed | Unsigned

(* [x]'s codes, a [-0.] read as [+0.] where [z] is [Unsigned]. *)
let codes_of z x =
  match z with
  | Signed -> W.codes x
  | Unsigned -> W.codes (Nx.add x (Nx.zeros_like x))

(* A jvp's values bit for bit, and its tangents' codes. *)
let jvp_codes z (y, dy) = (codes2 y, (codes_of z (fst dy), codes_of z (snd dy)))

type kind = Real | Complex

let pp_kind ppf k =
  Format.pp_print_string ppf
    (match k with Real -> "float64" | Complex -> "complex128")

(* Arrays from elements' real parts, and from their real and imaginary parts. *)
let real shape parts = Nx.create f64 shape (Array.map fst parts)

let complex shape parts =
  Nx.create c128 shape (Array.map (fun (re, im) -> { Complex.re; im }) parts)

let pp_parts ppf parts =
  Format.pp_print_list
    ~pp_sep:(fun ppf () -> Format.pp_print_string ppf "; ")
    (fun ppf (re, im) -> Format.fprintf ppf "%h%+hi" re im)
    ppf (Array.to_list parts)

(* Elements that break code: signed zeros, NaN, infinities, a tiny normal float,
   and the logarithm's domain on both sides. *)
let special =
  Gen.of_list
    [
      -2.;
      -0.;
      0.;
      0.5;
      3.;
      Float.nan;
      Float.infinity;
      Float.neg_infinity;
      1e-300;
    ]

let imaginary = Gen.of_list [ 0.; -0.; 1.5; -2. ]
let tangent = Gen.of_list [ 1.; -1.; 0.5; -0. ]
let elements n re im = Gen.(array ~size:(constant n) (pair re im))

let negative_zero (re, im) =
  Int64.bits_of_float re = Int64.min_int
  || Int64.bits_of_float im = Int64.min_int

let has_nan = Array.exists (fun (re, im) -> Float.is_nan re || Float.is_nan im)

(* A switch of one array *)

type case = {
  kind : kind;
  shape : int array;
  branches : branch list;
  taken : int;
  x : (float * float) array;
  t : (float * float) array;
}

let pp_case ppf c =
  Format.fprintf ppf "%a [%s], branch %d of [%a], x = [%a], t = [%a]" pp_kind
    c.kind (ints c.shape) c.taken pp_branches c.branches pp_parts c.x pp_parts
    c.t

let shapes = [ [||]; [| 0 |]; [| 1 |]; [| 3 |] ]

let cases =
  Gen.(
    (let* kind, shape, branches =
       triple
         (of_list [ Real; Complex ])
         (of_list shapes)
         (list ~size:(int_range 1 3) (of_list all_branches))
     in
     let n = Array.fold_left ( * ) 1 shape in
     let+ taken = int_range 0 (List.length branches - 1)
     and+ x = elements n special imaginary
     and+ t = elements n tangent tangent in
     { kind; shape; branches; taken; x; t })
    |> with_pp pp_case)

(* Where the taken branch gives a result no derivative that another branch gives
   one. *)
let joined bs taken =
  let r0, r1 = reads (List.nth bs taken) in
  List.exists
    (fun b ->
      let s0, s1 = reads b in
      (s0 && not r0) || (s1 && not r1))
    bs

let covers c =
  cover "a complex dtype" (c.kind = Complex);
  cover "no element" (Array.length c.x = 0);
  cover "one element" (c.shape = [| 1 |]);
  cover "a taken branch that reads nothing"
    (List.nth c.branches c.taken = Constant);
  cover "a result only another branch derives" (joined c.branches c.taken);
  cover "a -0. element" (Array.exists negative_zero c.x);
  cover "a NaN element" (has_nan c.x)

(* What a function computes after the switch: the first result plus a term of
   derivative [-0.], and the logarithm of the second, of infinite derivative at
   a zero. *)
let after x (a, b) = (Nx.add a (Nx.mul x (Nx.neg (Nx.zeros_like x))), Nx.log b)

(* Where a traced switch's zero meets [after]'s infinite partial derivative: the
   taken branch's second result is its constant zero, and another branch derives
   it, so a traced switch gives it the tangent [+0.]. *)
let meets_infinite bs taken =
  List.nth bs taken = Constant && List.exists (fun b -> snd (reads b)) bs

(* The switch's value and derivatives against the taken branch's written out, by
   each route, alone and followed by [after]. *)
let written_out re x t c =
  let k = index c.taken in
  let written x = branch (List.nth c.branches c.taken) x () in
  let jvp z f = jvp_codes z (Rune.jvp T.tensor (p2 ()) f x t) in
  let grad z f = codes_of z (Rune.grad T.tensor (objective re f) x) in
  let followed f x = after x (f x) in
  let value = codes2 (written x) in
  let infinite = meets_infinite c.branches c.taken in
  cover "a traced switch's zero beside finite partial derivatives"
    (joined c.branches c.taken && not infinite);
  List.iter
    (fun (route, name) ->
      let z = match route with Read -> Signed | Traced -> Unsigned in
      let f = switched route c.branches k in
      equal ~msg:(name ^ " value") codes2_t value (codes2 (f x));
      equal ~msg:(name ^ " jvp") jvp_t (jvp z written) (jvp z f);
      equal ~msg:(name ^ " grad") W.codes_t (grad z written) (grad z f);
      if route = Read || not infinite then
        equal ~msg:(name ^ " jvp, followed") jvp_t
          (jvp z (followed written))
          (jvp z (followed f));
      equal ~msg:(name ^ " grad, followed") W.codes_t
        (grad z (followed written))
        (grad z (followed f)))
    [ (Read, "read"); (Traced, "traced") ]

(* A taken branch that reads nothing beside one that reads [x], at [-0.] of a
   complex dtype; no element; NaN, a zero and the logarithm's outside. *)
let written_examples =
  [
    {
      kind = Complex;
      shape = [| 1 |];
      branches = [ Constant; Sine ];
      taken = 0;
      x = [| (-0., 0.) |];
      t = [| (1., 1.) |];
    };
    {
      kind = Real;
      shape = [| 0 |];
      branches = [ Logarithm ];
      taken = 0;
      x = [||];
      t = [||];
    };
    {
      kind = Real;
      shape = [| 3 |];
      branches = [ Logarithm; Square ];
      taken = 0;
      x = [| (Float.nan, 0.); (0., 0.); (-2., 0.) |];
      t = [| (1., 0.); (-1., 0.); (0.5, 0.) |];
    };
  ]

let law_written c =
  covers c;
  match c.kind with
  | Real -> written_out Fun.id (real c.shape c.x) (real c.shape c.t) c
  | Complex ->
      written_out (Nx.real f64) (complex c.shape c.x) (complex c.shape c.t) c

(* Maps *)

(* The lanes' index: one every lane shares, or one per lane. *)
type lane_index = Shared of int | Laned of int array

type lanes = {
  kind : kind;
  branches : branch list;
  idx : lane_index;
  xs : (float * float) array; (* One element per lane. *)
  ts : (float * float) array;
}

let pp_lanes ppf (c : lanes) =
  Format.fprintf ppf "%a, [%a], %s, xs = [%a], ts = [%a]" pp_kind c.kind
    pp_branches c.branches
    (match c.idx with
    | Shared k -> Printf.sprintf "every lane branch %d" k
    | Laned ks -> Printf.sprintf "lanes' branches [%s]" (ints ks))
    pp_parts c.xs pp_parts c.ts

let lanes_cases =
  Gen.(
    (let* kind, branches, n =
       triple
         (of_list [ Real; Complex ])
         (list ~size:(int_range 1 3) (of_list all_branches))
         (int_range 0 4)
     in
     let k = int_range 0 (List.length branches - 1) in
     let+ idx =
       frequency
         [
           (1, map (fun k -> Shared k) k);
           (3, map (fun ks -> Laned ks) (array ~size:(constant n) k));
         ]
     and+ xs = elements n special imaginary
     and+ ts = elements n tangent tangent in
     { kind; branches; idx; xs; ts })
    |> with_pp pp_lanes)

let lane_ints ks =
  Nx.create Nx.int32 [| Array.length ks |] (Array.map Int32.of_int ks)

(* [f k x t] mapped over the lanes of [xs] and [ts], [k] each lane's index. *)
let mapped q idx f xs ts =
  match idx with
  | Shared k ->
      Rune.vmap T.(tensor @-> tensor @-> returns q) (f (index k)) xs ts
  | Laned ks ->
      Rune.vmap
        T.(tensor @-> tensor @-> tensor @-> returns q)
        f (lane_ints ks) xs ts

(* Each lane's own branch written out, against the map of the switch, by each
   route and with each transformation inside and around the map. Lanes that part
   are held, so a derivative's zeros take either sign. *)
let lanes_agree re xs ts (c : lanes) =
  let n = Nx.dim 0 xs in
  let taken j =
    let k = match c.idx with Shared k -> k | Laned ks -> ks.(j) in
    fun x -> branch (List.nth c.branches k) x ()
  in
  let each f =
    let rows =
      List.init n (fun j -> f (taken j) (Nx.get [ j ] xs) (Nx.get [ j ] ts))
    in
    fun pick ->
      if n = 0 then Nx.zeros_like xs else Nx.stack (List.map pick rows)
  in
  let values = each (fun f x _ -> f x) in
  let value = codes2 (values fst, values snd) in
  let jvps = each (fun f x t -> Rune.jvp T.tensor (p2 ()) f x t) in
  let jvp_codes = jvp_codes Unsigned and grad_codes = codes_of Unsigned in
  let tangents =
    jvp_codes
      ( (jvps (fun r -> fst (fst r)), jvps (fun r -> snd (fst r))),
        (jvps (fun r -> fst (snd r)), jvps (fun r -> snd (snd r))) )
  in
  let gradient =
    grad_codes
      (each (fun f x _ -> Rune.grad T.tensor (objective re f) x) Fun.id)
  in
  List.iter
    (fun (route, name) ->
      let sw k x = switched route c.branches k x in
      let map_sw xs = mapped (p2 ()) c.idx (fun k x _ -> sw k x) xs ts in
      equal ~msg:(name ^ " vmap") codes2_t value (codes2 (map_sw xs));
      equal ~msg:(name ^ " jvp of vmap") jvp_t tangents
        (jvp_codes (Rune.jvp T.tensor (p2 ()) map_sw xs ts));
      equal ~msg:(name ^ " vmap of jvp") jvp_t tangents
        (jvp_codes
           (mapped
              T.(pair (pair tensor tensor) (pair tensor tensor))
              c.idx
              (fun k x t -> Rune.jvp T.tensor (p2 ()) (sw k) x t)
              xs ts));
      equal ~msg:(name ^ " grad of vmap") W.codes_t gradient
        (grad_codes (Rune.grad T.tensor (objective re map_sw) xs));
      equal ~msg:(name ^ " vmap of grad") W.codes_t gradient
        (grad_codes
           (mapped T.tensor c.idx
              (fun k x _ -> Rune.grad T.tensor (objective re (sw k)) x)
              xs ts)))
    [ (Read, "read"); (Traced, "traced") ]

(* Lanes taking different branches, one reading nothing, a NaN lane; one lane of
   a complex dtype under a shared index; no lane. *)
let lanes_examples : lanes list =
  [
    {
      kind = Real;
      branches = [ Constant; Signed_zero ];
      idx = Laned [| 0; 1; 1 |];
      xs = [| (-0., 0.); (Float.nan, 0.); (0., 0.) |];
      ts = [| (1., 0.); (1., 0.); (-1., 0.) |];
    };
    {
      kind = Complex;
      branches = [ Sine; Square ];
      idx = Shared 1;
      xs = [| (0.5, -2.) |];
      ts = [| (1., -1.) |];
    };
    {
      kind = Real;
      branches = [ Square ];
      idx = Laned [||];
      xs = [||];
      ts = [||];
    };
  ]

let law_lanes_written (c : lanes) =
  let n = Array.length c.xs in
  cover "a complex dtype" (c.kind = Complex);
  cover "no lane" (n = 0);
  cover "one lane" (n = 1);
  cover "a shared index" (match c.idx with Shared _ -> true | _ -> false);
  (match c.idx with
  | Shared _ -> ()
  | Laned ks ->
      let b j = List.nth c.branches ks.(j) in
      cover "lanes taking different branches"
        (Array.exists (fun k -> k <> ks.(0)) ks);
      cover "a lane's branch reads nothing, another's reads its operand"
        (Array.exists (fun j -> b j = Constant) (Array.init n Fun.id)
        && Array.exists (fun j -> b j <> Constant) (Array.init n Fun.id)));
  cover "a NaN lane" (has_nan c.xs);
  match c.kind with
  | Real -> lanes_agree Fun.id (real [| n |] c.xs) (real [| n |] c.ts) c
  | Complex ->
      lanes_agree (Nx.real f64) (complex [| n |] c.xs) (complex [| n |] c.ts) c

(* Compiled *)

(* A compiled switch of every branch, its index an argument: its value, jvp and
   gradient, and those of its map over three lanes, each lane its own index. *)
let compiled_calls re =
  let sw k x = switched Read all_branches k x in
  let out = T.(pair (pair (p2 ()) (p2 ())) tensor) in
  let one =
    Rune.jit
      T.(tensor @-> tensor @-> tensor @-> returns out)
      (fun k x t ->
        ( Rune.jvp T.tensor (p2 ()) (sw k) x t,
          Rune.grad T.tensor (objective re (sw k)) x ))
  in
  let lanes =
    Rune.jit
      T.(tensor @-> tensor @-> tensor @-> returns out)
      (fun ks xs ts ->
        let map_sw xs =
          Rune.vmap T.(tensor @-> tensor @-> returns (p2 ())) sw ks xs
        in
        ( Rune.jvp T.tensor (p2 ()) map_sw xs ts,
          Rune.grad T.tensor (objective re map_sw) xs ))
  in
  (one, lanes)

let real_calls = lazy (compiled_calls Fun.id)
let complex_calls = lazy (compiled_calls (Nx.real f64))

type compiled = {
  kind : kind;
  shape : int array;
  taken : int;
  x : (float * float) array;
  t : (float * float) array;
  ks : int array; (* Three lanes' indices. *)
  xs : (float * float) array;
  ts : (float * float) array;
}

let pp_compiled ppf (c : compiled) =
  Format.fprintf ppf
    "%a [%s], branch %d, x = [%a], t = [%a]; lanes [%s], xs = [%a], ts = [%a]"
    pp_kind c.kind (ints c.shape) c.taken pp_parts c.x pp_parts c.t (ints c.ks)
    pp_parts c.xs pp_parts c.ts

let compiled_cases =
  let nb = List.length all_branches in
  Gen.(
    (let* kind, shape =
       pair (of_list [ Real; Complex ]) (of_list [ [||]; [| 3 |] ])
     in
     let n = Array.fold_left ( * ) 1 shape in
     let+ taken = int_range 0 (nb - 1)
     and+ x = elements n special imaginary
     and+ t = elements n tangent tangent
     and+ ks = array ~size:(constant 3) (int_range 0 (nb - 1))
     and+ xs = elements 3 special imaginary
     and+ ts = elements 3 tangent tangent in
     { kind; shape; taken; x; t; ks; xs; ts })
    |> with_pp pp_compiled)

let compiled_examples : compiled list =
  [
    {
      kind = Complex;
      shape = [| 3 |];
      taken = 3;
      x = [| (Float.nan, 0.); (0., -0.); (-2., 1.5) |];
      t = [| (1., 0.); (-1., 0.5); (-0., 1.) |];
      ks = [| 0; 3; 4 |];
      xs = [| (0.5, 0.); (-0., 0.); (Float.infinity, -2.) |];
      ts = [| (1., 1.); (-1., 0.); (0.5, -0.) |];
    };
  ]

(* [f ()], which compiles: no call it makes is evaluated. *)
let compiled f =
  let before = Rune.evaluations () in
  let r = f () in
  equal ~msg:"no call evaluated" int 0 (Rune.evaluations () - before);
  r

let calls_agree re (one, lanes) x t xs ts (c : compiled) =
  let sw k x = switched Read all_branches k x in
  let eager k x t =
    ( Rune.jvp T.tensor (p2 ()) (sw k) x t,
      Rune.grad T.tensor (objective re (sw k)) x )
  in
  let both z ((y, g) : _ * _) = (jvp_codes z y, codes_of z g) in
  let t_ = Testable.pair jvp_t W.codes_t in
  let k = index c.taken and ks = lane_ints c.ks in
  (* A traced switch's zero reaches the results alone, where it reads as no
     derivative does; around the map, held lanes give zeros of either sign. *)
  equal ~msg:"jit" t_
    (both Signed (eager k x t))
    (both Signed (compiled (fun () -> one k x t)));
  let map_sw xs =
    Rune.vmap T.(tensor @-> tensor @-> returns (p2 ())) sw ks xs
  in
  let expected =
    ( Rune.jvp T.tensor (p2 ()) map_sw xs ts,
      Rune.grad T.tensor (objective re map_sw) xs )
  in
  equal ~msg:"jit of vmap" t_ (both Unsigned expected)
    (both Unsigned (compiled (fun () -> lanes ks xs ts)))

let law_compiled (c : compiled) =
  Rune_support.Compiled.here ();
  cover "a complex dtype" (c.kind = Complex);
  cover "a NaN element" (has_nan c.x || has_nan c.xs);
  cover "lanes taking different branches"
    (Array.exists (fun k -> k <> c.ks.(0)) c.ks);
  match c.kind with
  | Real ->
      calls_agree Fun.id (Lazy.force real_calls) (real c.shape c.x)
        (real c.shape c.t) (real [| 3 |] c.xs) (real [| 3 |] c.ts) c
  | Complex ->
      calls_agree (Nx.real f64) (Lazy.force complex_calls) (complex c.shape c.x)
        (complex c.shape c.t) (complex [| 3 |] c.xs) (complex [| 3 |] c.ts) c

(* What reverse mode keeps

   A branch keeps a value its tangent reads through movements as the fewest
   bytes they pass through, measured on a device of its own: the bytes a
   pullback holds, beyond the arguments made before it. *)

let held_after kept keep =
  let held = Rune_support.Memory.held keep in
  ignore (Sys.opaque_identity !kept);
  kept := [];
  held

(* A scan whose step switches on its index row, each step taking a branch that
   multiplies the carry [c] by values the step reads, stacks what the branch
   keeps, beyond the rows and the capture [w] it reads where they lie. Of [s =
   sin w], with [s] and [s]'s transpose, [s] a step; with the first row of [s],
   the row; with [s] and its first row, [s]; with its rows 0 to 23 and 8 to 31,
   [s]. Of the row [r] or [w], with it or its transpose, nothing. *)
let test_moved_kept () =
  let module Memory = Rune_support.Memory in
  let m = 32 and rows = 8 in
  let f32 = Nx.float32 in
  let x = Nx.place Memory.On.on (Nx.ones f32 [| m; m |]) in
  let w = Nx.place Memory.On.on (Nx.full f32 [| m; m |] 0.5) in
  let is = Nx.place Memory.On.on (Nx.full Nx.int32 [| rows |] 1l) in
  let rs = Nx.place Memory.On.on (Nx.full f32 [| rows; m; m |] 0.25) in
  let kept = ref [] in
  let held body =
    let step c (i, r) =
      ( Rune.switch T.tensor i [ (fun () -> Nx.neg c); (fun () -> body c w r) ],
        () )
    in
    held_after kept (fun () ->
        kept :=
          Rune.vjp'
            (fun c ->
              fst
                (Rune.scan T.tensor
                   T.(pair tensor tensor)
                   T.unit step ~init:c (is, rs)))
            x
          :: !kept)
  in
  (* The bytes of the result and [k] values of [m; m] and [e] more elements a
     step. *)
  let bytes ?(e = 0) k = 4 * ((m * m) + (rows * ((m * m * k) + e))) in
  let part a b v = Nx.slice [ Nx.R (a, b) ] v in
  equal ~msg:"a value and its transpose" int (bytes 1)
    (held (fun c w _ ->
         let s = Nx.sin w in
         Nx.add (Nx.mul c s) (Nx.mul c (Nx.transpose s))));
  equal ~msg:"a row of a value" int (bytes ~e:m 0)
    (held (fun c w _ -> Nx.mul c (part 0 1 (Nx.sin w))));
  equal ~msg:"a value and a row of it" int (bytes 1)
    (held (fun c w _ ->
         let s = Nx.sin w in
         Nx.add (Nx.mul c s) (Nx.mul c (part 0 1 s))));
  equal ~msg:"two overlapping slices of a value" int (bytes 1)
    (held (fun c w _ ->
         let s = Nx.sin w in
         Nx.add
           (Nx.pad [| (0, 8); (0, 0) |] 0. (Nx.mul (part 0 24 c) (part 0 24 s)))
           (Nx.pad [| (8, 0); (0, 0) |] 0. (Nx.mul (part 8 32 c) (part 8 32 s)))));
  equal ~msg:"the row" int (bytes 0) (held (fun c _ r -> Nx.mul c r));
  equal ~msg:"the row's transpose" int (bytes 0)
    (held (fun c _ r -> Nx.mul c (Nx.transpose r)));
  equal ~msg:"a captured array's transpose" int (bytes 0)
    (held (fun c w _ -> Nx.mul c (Nx.transpose w)));
  (* The step computes [s = exp (r * w)] and the branch reads it: the scan keeps
     what the branch reads of [s], at the fewest bytes. *)
  let held_computed body =
    let step c (i, r) =
      let s = Nx.exp (Nx.mul r w) in
      (Rune.switch T.tensor i [ (fun () -> Nx.neg c); (fun () -> body c s) ], ())
    in
    held_after kept (fun () ->
        kept :=
          Rune.vjp'
            (fun c ->
              fst
                (Rune.scan T.tensor
                   T.(pair tensor tensor)
                   T.unit step ~init:c (is, rs)))
            x
          :: !kept)
  in
  equal ~msg:"a computed value's row, broadcast" int (bytes ~e:m 0)
    (held_computed (fun c s ->
         Nx.mul c (Nx.broadcast_to [| m; m |] (part 0 1 s))));
  equal ~msg:"a computed value's half" int
    (bytes ~e:(m * m / 2) 0)
    (held_computed (fun c s ->
         Nx.concatenate ~axis:0
           [ Nx.mul (part 0 16 c) (part 0 16 s); part 16 32 c ]));
  ignore (Sys.opaque_identity (x, w, is, rs))

(* Compiled, over an index the trace does not know: a gradient through a branch
   that reads [s = sin c] and [s]'s transpose holds what one that reads [s]
   twice does. *)
let test_moved_compiled () =
  Rune_support.Compiled.here ();
  let m = 64 in
  let x = Nx.ones Nx.float32 [| m; m |] in
  let footprint body =
    let g x =
      (* [1], as every sum here is finite. *)
      let i = Nx.cast Nx.int32 (Nx.isfinite (Nx.sum x)) in
      Rune.grad T.tensor
        (fun c ->
          Nx.sum
            (Rune.switch T.tensor i
               [ (fun () -> Nx.neg c); (fun () -> body c (Nx.sin c)) ]))
        x
    in
    List.fold_left
      (fun bytes (r, k) -> if Rig.equal r Rig.host then bytes + k else bytes)
      0
      (Rune.footprint T.(tensor @-> returns tensor) g x)
  in
  equal ~msg:"a value and its transpose" int
    (footprint (fun c s -> Nx.add (Nx.mul c s) (Nx.mul c s)))
    (footprint (fun c s -> Nx.add (Nx.mul c s) (Nx.mul c (Nx.transpose s))))

(* A branch whose result multiplies [c] by [v] moved to [c]'s shape, and adds
   the sum of [v]'s squares, [v] an argument or its square. *)
type moved_value = Argument | Square

let pp_moved_value ppf v =
  Format.pp_print_string ppf
    (match v with Argument -> "an argument" | Square -> "a square")

let moved_branch m mv v (c, x) =
  let x = match v with Argument -> x | Square -> Nx.mul x x in
  Nx.add
    (Nx.sum (Nx.mul c (Rune_support.Movements.apply m mv x)))
    (Nx.sum (Nx.mul x x))

let moved_pair = T.(pair tensor tensor)

let moved_switched m mv v k (c, x) =
  Rune.switch T.tensor
    (Nx.scalar Nx.int32 (Int32.of_int k))
    [ (fun () -> Nx.sum (Nx.mul c c)); (fun () -> moved_branch m mv v (c, x)) ]

type moved = {
  mv : Rune_support.Movements.t;
  v : moved_value;
  k : int;  (** The branch taken. *)
  m : int;
  c : float array;
  x : float array;
}

let pp_moved ppf c =
  Format.fprintf ppf "%a of %a, branch %d, m %d" Rune_support.Movements.pp c.mv
    pp_moved_value c.v c.k c.m

let moved_gen ms =
  let open Gen in
  let elements = of_list Rune_support.Movements.elements in
  (let* mv = of_list Rune_support.Movements.all
   and+ v = of_list [ Argument; Square ]
   and+ k = of_list [ 0; 1 ]
   and+ m = of_list ms in
   let n = Array.fold_left ( * ) 1 (Rune_support.Movements.source m mv) in
   let+ c = array ~size:(constant (m * m)) elements
   and+ x = array ~size:(constant n) elements in
   { mv; v; k; m; c; x })
  |> with_pp pp_moved

let moved_args c =
  ( Nx.create f64 [| c.m; c.m |] c.c,
    Nx.create f64 (Rune_support.Movements.source c.m c.mv) c.x )

(* The gradient through the switch, and the taken branch's own. *)
let moved_grads c =
  let args = moved_args c in
  let taken =
    if c.k = 0 then fun (c, _) -> Nx.sum (Nx.mul c c)
    else moved_branch c.m c.mv c.v
  in
  (args, Rune.grad moved_pair taken args)

let moved_covers c =
  List.iter
    (fun mv ->
      cover (Format.asprintf "%a" Rune_support.Movements.pp mv) (c.mv = mv))
    Rune_support.Movements.all;
  cover "the moved branch" (c.k = 1)

let law_moved c =
  moved_covers c;
  cover "an empty value" (c.m = 0);
  let args, (gc, gx) = moved_grads c in
  let sc, sx = Rune.grad moved_pair (moved_switched c.m c.mv c.v c.k) args in
  equal ~msg:"c" close gc sc;
  equal ~msg:"x" close gx sx

(* One compiled gradient per movement, value and branch, at [m = 3]. *)
let moved_jits =
  List.concat_map
    (fun mv ->
      List.concat_map
        (fun v ->
          List.map
            (fun k ->
              ( (mv, v, k),
                lazy
                  (Rune.jit
                     T.(moved_pair @-> returns moved_pair)
                     (Rune.grad moved_pair (moved_switched 3 mv v k))) ))
            [ 0; 1 ])
        [ Argument; Square ])
    Rune_support.Movements.all

let law_moved_compiled c =
  Rune_support.Compiled.here ();
  moved_covers c;
  let args, (gc, gx) = moved_grads c in
  let sc, sx = Lazy.force (List.assoc (c.mv, c.v, c.k) moved_jits) args in
  equal ~msg:"c" close gc sc;
  equal ~msg:"x" close gx sx

(* rune.mli's Paths chosen by data: an array the taken branch gives no
   derivative, where the other branch gives one, receives none from a switch
   that reads its index, and [+0.] from one whose index is traced, under jit: a
   zero of the other sign beside a [-0.], and NaN times an infinite partial
   derivative. *)
let test_filled () =
  Rune_support.Compiled.here ();
  let first x = Nx.less_s x 3. in
  let codes x = W.codes x in
  (* Forward: the logarithm of a result the first branch gives no tangent. *)
  let forward x =
    Nx.log (Rune.cond' (first x) (fun () -> Nx.zeros_like x) (fun () -> x))
  in
  let tangent x = snd (Rune.jvp' forward x (Nx.ones_like x)) in
  equal ~msg:"forward, read" W.codes_t
    (codes (scalar 0.))
    (codes (tangent (scalar 2.)));
  equal ~msg:"forward, traced" W.codes_t
    (codes (scalar Float.nan))
    (codes (Rune.jit' tangent (scalar 2.)));
  (* Reverse: [x * -0.] beside a first branch that reads nothing of [x]. *)
  let signed x =
    Nx.add
      (Rune.cond' (first x) (fun () -> Nx.ones_like x) (fun () -> x))
      (Nx.mul_s x (-0.))
  in
  let g = Rune.grad' signed in
  equal ~msg:"reverse, read" W.codes_t
    (codes (scalar (-0.)))
    (codes (g (scalar 2.)));
  equal ~msg:"reverse, traced" W.codes_t
    (codes (scalar 0.))
    (codes (Rune.jit' g (scalar 2.)));
  (* rune.mli's example: [sqrt]'s infinite partial derivative at [0.]. *)
  let f x =
    let u = Nx.sqrt x in
    Rune.cond' (Nx.less_s x 1.) (fun () -> Nx.ones_like u) (fun () -> u)
  in
  equal ~msg:"the example, read" W.codes_t
    (codes (scalar 0.))
    (codes (Rune.grad' f (scalar 0.)));
  equal ~msg:"the example, traced" W.codes_t
    (codes (scalar Float.nan))
    (codes (Rune.jit' (Rune.grad' f) (scalar 0.)))

(* A branch that reads one element of a captured array twice, as a function that
   reads its parameters each time it is applied: compiled, each read has the
   element, from an array of the branch's size and from a large one. *)
let test_repeated_read n =
  Rune_support.Compiled.here ();
  let loss p z =
    let k () = Nx.get [ 0 ] p in
    Rune.cond' (Nx.greater_s z 0.)
      (fun () -> Nx.add (Nx.mul (k ()) z) (Nx.mul (k ()) (Nx.sin z)))
      (fun () -> z)
  in
  let p = Nx.full f64 [| n |] 3. in
  let grad =
    Rune.jit
      T.(tensor @-> tensor @-> returns tensor)
      (fun p z -> Rune.grad' (loss p) z)
  in
  equal ~msg:"taken" close
    (scalar (3. +. (3. *. cos 0.5)))
    (grad p (scalar 0.5));
  equal ~msg:"untaken" close (scalar 1.) (grad p (scalar (-0.5)))

let () =
  exit
    (run "rune switch"
       [
         test "the taken branch's values" test_values;
         test "switch picks its branch" test_switch;
         test "the untaken branch computes nothing" test_untaken;
         test "each branch is traced once" test_traced_once;
         test "a read in a branch raises" test_reads;
         test "the documented examples" test_examples;
         test "the taken branch's derivatives" test_derivatives;
         test "a total's tangent is the taken branch's" test_total_derivatives;
         test "maps" test_maps;
         test "a lane computes only its branch" test_lane_masks;
         prop ~examples:lane_examples "each lane takes its own branch"
           lane_cases law_lanes;
         test "a lane's zero gradient keeps its sign" test_lane_zeros;
         test "lanes under a trace" test_traced_lanes;
         test "nested lane masks" test_nested_masks;
         test "lanes in a branch" test_lanes_in_branch;
         test "refusals" test_refusals;
         test "an index out of range raises" test_out_of_range;
         test "stated cases" test_stated;
         test "a switch compiles under jit" test_compiled;
         test "a later branch updates the results of the one before"
           test_branch_storage;
         test "a moved value is kept at its fewest bytes" test_moved_kept;
         test "compiled, a moved value is kept at its fewest bytes"
           test_moved_compiled;
         prop "grad over moved values is the taken branch's"
           (moved_gen [ 0; 1; 3 ])
           law_moved;
         prop "jit of grad over moved values is the taken branch's"
           (moved_gen [ 3 ]) law_moved_compiled;
         prop ~examples:written_examples
           "a switch is its taken branch written out" cases law_written;
         prop ~examples:lanes_examples "each lane is its own branch written out"
           lanes_cases law_lanes_written;
         prop ~examples:compiled_examples
           "a compiled switch computes eager's derivatives" compiled_cases
           law_compiled;
         Windtrap.cases "a branch reads one element twice" ~id:string_of_int
           [ 1; 5; 64 ] test_repeated_read;
         test "a traced switch fills a missing derivative with a zero"
           test_filled;
       ])
