(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Jera.Linear. The trusted side is Nx.solve on the matrix the test builds
   itself, the bounds the solvers state, computed in OCaml floats, the
   closed-form derivative of a solution, d u = −A⁻¹ (d A) u, and lanes solved
   one at a time. *)

open Windtrap
open Jera

let f64 = Nx.float64
let scalar x = Nx.scalar f64 x
let vec a = Nx.create f64 [| Array.length a |] a
let one = Nx.Ptree.tensor
let product a u = Nx.matmul a u
let norm x = Float.sqrt (Oracle.dot x x)
let raises_from fn f = raises_match (Exn.invalid_arg ~sub:fn) f

(* Machine epsilon and the least positive subnormal of float32, and float64's
   least positive subnormal. *)
let eps32 = Float.ldexp 1. (-23)
let eta32 = Float.ldexp 1. (-149)
let eta = Float.ldexp 1. (-1074)

(* A count of unknowns: none and one each in a fifth of the draws. *)
let unknowns =
  Gen.(frequency [ (1, constant 0); (1, constant 1); (3, int_range 2 9) ])

let size_covers r =
  cover "an empty system" (Nx.dim 0 r = 0);
  cover "one unknown" (Nx.dim 0 r = 1)

let pp_system ppf (a, r) = Format.fprintf ppf "a = %a@ r = %a" Nx.pp a Nx.pp r

(* A system of [n] unknowns, diagonally dominant so well conditioned: a matrix
   of entries in [-1, 1] plus [n + 1] on its diagonal, and a right-hand side. *)
let system =
  let open Gen in
  (let* n = unknowns in
   let+ a = list ~size:(constant (n * n)) (float_range (-1.) 1.)
   and+ r = list ~size:(constant n) (float_range (-10.) 10.) in
   let a = Nx.create f64 [| n; n |] (Array.of_list a) in
   let a = Nx.add a (Nx.mul_s (Nx.eye f64 n) (Float.of_int (n + 1))) in
   (a, Nx.create f64 [| n |] (Array.of_list r)))
  |> with_pp pp_system

(* A symmetric positive-definite system of [n] unknowns: [Bᵀ B + I] for [B] of
   entries in [-1, 1], and a right-hand side. *)
let spd =
  let open Gen in
  (let* n = unknowns in
   let+ b = list ~size:(constant (n * n)) (float_range (-1.) 1.)
   and+ r = list ~size:(constant n) (float_range (-10.) 10.) in
   let b = Nx.create f64 [| n; n |] (Array.of_list b) in
   let a = Nx.add (Nx.matmul (Nx.transpose b) b) (Nx.eye f64 n) in
   (a, Nx.create f64 [| n |] (Array.of_list r)))
  |> with_pp pp_system

let dense a r = Linear.solve one Linear.dense (product a) r
let banded width a r = Linear.solve one (Linear.banded ~width) (product a) r

let cg a r =
  Linear.solve one
    (Linear.cg ~rel:1e-12 ~budget:100 ~precondition:Fun.id)
    (product a) r

let gmres ~restart a r =
  Linear.solve one
    (Linear.gmres ~restart ~rel:1e-12 ~budget:100 ~precondition:Fun.id)
    (product a) r

(* Nx.solve on the matrix itself. For [system]'s matrices, of condition below
   about [2n + 1], both solutions meet a backward error of [16 n ε], so they
   agree to about [cond · 16 n ε], below 1e-12 for [n ≤ 9]. *)
let solution a r = if Nx.dim 0 r = 0 then r else Nx.solve a r
let near_solution = Oracle.tensor ~rel:1e-12 ~abs:1e-12 ()

(* The bound that Linear.dense states on the norm of its residual, in floats,
   [16 n ε (‖A‖ (‖u‖ + tiny) + ‖r‖ + tiny)], [tiny = η / ε]. *)
let dense_bound ~eps ~eta a u r =
  let n = Nx.dim 0 r and tiny = eta /. eps in
  let a = norm (Nx.reshape [| -1 |] a) in
  16. *. Float.of_int n *. eps *. ((a *. (norm u +. tiny)) +. norm r +. tiny)

(* [‖a u − r‖] of an answer, its residual computed in its dtype. *)
let residual a u r = norm (Nx.sub (product a u) r)

(* The bound of {!Linear.cg} and {!Linear.gmres}: [rel ‖r‖ + n η]. *)
let krylov_bound ~rel ~eta r =
  (rel *. norm r) +. (Float.of_int (Nx.dim 0 r) *. eta)

(* [x 2ᵉ], [e] within 1074 of 0, rounded once: by halves of [e], each of which a
   float holds. *)
let ldexp x e =
  Nx.mul_s (Nx.mul_s x (Float.ldexp 1. (e / 2))) (Float.ldexp 1. (e - (e / 2)))

(* The exponents of two for an operator and a right-hand side: one of them, or
   both, far enough from 0 that its square is no float. *)
let exponents =
  let open Gen in
  let far =
    let+ e = int_range 540 900 and+ below = bool in
    if below then -e else e
  in
  one_of
    [
      map (fun e -> (e, 0)) far;
      map (fun e -> (0, e)) far;
      map (fun e -> (e, e)) far;
    ]

(* Every number of these well-conditioned runs stays a normal float, so powers
   of two on the operator and the right-hand side pass through each step
   exactly: the run is the unscaled one's, its solution and its count of
   applications included. *)
let scaled_law solve ((a, r), (i, j)) =
  cover "squares of the operator underflow" (i < 0);
  cover "squares of the operator overflow" (i > 0);
  cover "squares of the right-hand side underflow" (j < 0);
  cover "squares of the right-hand side overflow" (j > 0);
  let plain = solve a r and scaled = solve (ldexp a i) (ldexp r j) in
  equal Oracle.status_t Converged (Oracle.status scaled);
  equal (Oracle.tensor ()) (Solution.get plain)
    (ldexp (Solution.get scaled) (i - j));
  equal int32
    (Nx.item [] (Solution.evaluations plain))
    (Nx.item [] (Solution.evaluations scaled))

(* That [s]'s error is [|a u − r|] at the [u] it returns, bit for bit. *)
let error_is_answers a r s =
  let u = Solution.best s in
  equal (Oracle.tensor ()) (Nx.abs (Nx.sub (product a u) r)) (Solution.error s)

(* A right-hand side at the subnormals has a solution there, which the floats
   hold to [η / 2] in each component: [Nx.solve]'s on the data scaled back to
   normal floats, rounded once. The two are rounded apart, so they differ by
   [η]. *)
let subnormal_law solve ((a, r), e) =
  let r = ldexp r e in
  let s = solve a r in
  let sizes = Array.map Float.abs (Oracle.floats r) in
  let top = Array.fold_left Float.max 0. sizes in
  cover "a right-hand side of a few η" (top > 0. && top < 100. *. eta);
  cover "a right-hand side of many η" (top >= 100. *. eta);
  equal Oracle.status_t Converged (Oracle.status s);
  equal
    (Oracle.tensor ~rel:1e-10 ~abs:eta ())
    (ldexp (solution a (ldexp r (-e))) e)
    (Solution.get s);
  error_is_answers a r s

(* Entries below 10⁻⁶ are 0, so that no exponent takes one to the subnormals,
   where it would lose bits. *)
let with_exponents g =
  let coarse x = Nx.where (Nx.less_s (Nx.abs x) 1e-6) (Nx.zeros_like x) x in
  Gen.pair (Gen.map (fun (a, r) -> (coarse a, coarse r)) g) exponents
  |> Gen.with_pp (fun ppf (ar, (i, j)) ->
      Format.fprintf ppf "%a@ a scaled by 2^%d, r by 2^%d" pp_system ar i j)

let at_subnormals g =
  Gen.(pair g (one_of [ int_range (-1074) (-1071); int_range (-1070) (-1026) ]))
  |> Gen.with_pp (fun ppf (ar, e) ->
      Format.fprintf ppf "%a@ r scaled by 2^%d" pp_system ar e)

(* [A + θ I] and its product, for a θ that a derivative tracks. *)
let shifted a theta u = Nx.add (product a u) (Nx.mul theta u)

(* The derivative of [Σ u] in the shift θ of [A + θ I], at θ = 0, through the
   solver [s]. *)
let grad_in_shift s a r =
  Rune.grad'
    (fun theta ->
      Nx.sum (Solution.get (Linear.solve one s (shifted a theta) r)))
    (scalar 0.)

(* A system of condition below 3 for the derivative and transformation tests,
   and its symmetric positive-definite companion [aᵀ a + I], of condition below
   50. *)
let fixed_a = Nx.create f64 [| 3; 3 |] [| 4.; 1.; 0.; 1.; 5.; 2.; 0.; 1.; 6. |]
let fixed_spd = Nx.add (Nx.matmul (Nx.transpose fixed_a) fixed_a) (Nx.eye f64 3)
let fixed_r = vec [| 1.; 2.; 3. |]

(* Dense *)

let dense_tests =
  [
    prop "u is Nx.solve's on the matrix" system (fun (a, r) ->
        size_covers r;
        equal near_solution (solution a r) (Solution.get (dense a r)));
    prop "its residual meets dense's bound" system (fun (a, r) ->
        let u = Solution.get (dense a r) in
        at_most float_exact
          ~than:(dense_bound ~eps:epsilon_float ~eta a u r)
          (residual a u r));
    test "in float32 its residual meets float32's bound" (fun () ->
        let a = Nx.cast Nx.float32 fixed_a and r = Nx.cast Nx.float32 fixed_r in
        let u = Solution.get (dense a r) in
        at_most float_exact
          ~than:(dense_bound ~eps:eps32 ~eta:eta32 a u r)
          (residual a u r));
    prop "its error is the residual's magnitude" system (fun (a, r) ->
        let s = dense a r in
        let u = Solution.get s in
        equal (Oracle.tensor ())
          (Nx.abs (Nx.sub (product a u) r))
          (Solution.error s));
    test "a subnormal solution of a large operator converges" (fun () ->
        (* u = 0.6 η rounds to η, so the residual 10 η − 6 η = 4 η is the least
           a float u gives, which the bound's η term must admit. *)
        let s =
          Linear.solve one Linear.dense
            (fun u -> Nx.mul_s u 10.)
            (vec [| 6. *. eta |])
        in
        equal (Oracle.tensor ()) (vec [| eta |]) (Solution.get s));
    test "it applies a once per unknown, to 0 and to its answer" (fun () ->
        let a = Nx.add (Nx.eye f64 5) (Nx.full f64 [| 5; 5 |] 0.1) in
        let s = dense a (Nx.ones f64 [| 5 |]) in
        equal int32 7l (Nx.item [] (Solution.evaluations s)));
    prop "grad in r is A⁻ᵀ 1" system (fun (a, r) ->
        let expected =
          if Nx.dim 0 r = 0 then r
          else Nx.solve (Nx.transpose a) (Nx.ones_like r)
        in
        equal near_solution expected
          (Rune.grad' (fun r -> Nx.sum (Solution.get (dense a r))) r));
    prop "grad in the operator is −1ᵀ A⁻¹ A⁻¹ r" system (fun (a, r) ->
        let expected =
          if Nx.dim 0 r = 0 then scalar 0.
          else Nx.neg (Nx.sum (Nx.solve a (Nx.solve a r)))
        in
        equal near_solution expected (grad_in_shift Linear.dense a r));
    prop "jvp in the operator is −A⁻¹ A⁻¹ r" system (fun (a, r) ->
        let expected =
          if Nx.dim 0 r = 0 then r else Nx.neg (Nx.solve a (Nx.solve a r))
        in
        let _, t =
          Rune.jvp'
            (fun theta ->
              Solution.get (Linear.solve one Linear.dense (shifted a theta) r))
            (scalar 0.) (scalar 1.)
        in
        equal near_solution expected t);
    test "compiled equals eager on 96 unknowns" (fun () ->
        Compiled.here ();
        (* A matrix of condition below 3: both answers meet the backward error
           16 n ε, so they agree to about 1e-13. *)
        let n = 96 in
        let m =
          Nx.add
            (Nx.mul_s (Nx.eye f64 n) (Float.of_int n))
            (Nx.sin
               (Nx.reshape [| n; n |]
                  (Nx.arange_f f64 0. (Float.of_int (n * n)) 1.)))
        in
        let f r = Solution.get (dense m r) in
        let r = Nx.linspace f64 (-1.) 1. n in
        equal (Oracle.tensor ~rel:1e-12 ~abs:1e-15 ()) (f r) (Rune.jit' f r));
    test "lanes of a vmap solve their own systems" (fun () ->
        let rs = Nx.create f64 [| 2; 3 |] [| 1.; 2.; 3.; -1.; 0.; 5. |] in
        let one_lane i = Solution.get (dense fixed_a (Nx.get [ i ] rs)) in
        equal (Oracle.tensor ())
          (Nx.stack [ one_lane 0; one_lane 1 ])
          (Rune.vmap' (fun r -> Solution.get (dense fixed_a r)) rs));
  ]

(* Banded *)

(* A system of [n] unknowns whose matrix has entries in [-1, 1] within [w] of
   the diagonal, plus [2w + 2] on it, so strictly diagonally dominant; [w] may
   exceed [n]. *)
let band =
  let open Gen in
  (let* n = frequency [ (1, constant 0); (4, int_range 1 12) ] in
   let* w = int_range 0 3 in
   let+ a = list ~size:(constant (n * n)) (float_range (-1.) 1.)
   and+ r = list ~size:(constant n) (float_range (-10.) 10.) in
   let a = Nx.create f64 [| n; n |] (Array.of_list a) in
   let i = Nx.reshape [| n; 1 |] (Nx.arange Nx.int32 0 n 1)
   and j = Nx.reshape [| 1; n |] (Nx.arange Nx.int32 0 n 1) in
   let inside = Nx.less_equal_s (Nx.abs (Nx.sub i j)) (Int32.of_int w) in
   let a = Nx.where inside a (Nx.zeros_like a) in
   let a = Nx.add a (Nx.mul_s (Nx.eye f64 n) (Float.of_int ((2 * w) + 2))) in
   (w, (a, Nx.create f64 [| n |] (Array.of_list r))))
  |> with_pp (fun ppf (w, ar) -> Format.fprintf ppf "w = %d@ %a" w pp_system ar)

let banded_tests =
  [
    prop "u is Nx.solve's on the matrix" band (fun (w, (a, r)) ->
        cover "an empty system" (Nx.dim 0 r = 0);
        cover "a band wider than the system" (2 * w >= Nx.dim 0 r);
        cover "a band narrower than the system" ((2 * w) + 1 < Nx.dim 0 r);
        equal near_solution (solution a r) (Solution.get (banded w a r)));
    test "rows are interchanged where the diagonal is zero" (fun () ->
        (* A tridiagonal matrix with a zero diagonal, non-singular. Its rows
           read x₂ = 1, x₁ + 2 x₃ = 2, 3 x₂ + x₄ = 3 and 2 x₃ = 4. *)
        let a =
          Nx.create f64 [| 4; 4 |]
            [| 0.; 1.; 0.; 0.; 1.; 0.; 2.; 0.; 0.; 3.; 0.; 1.; 0.; 0.; 2.; 0. |]
        in
        equal
          (Oracle.tensor ~rel:1e-15 ~abs:1e-15 ())
          (vec [| -2.; 1.; 2.; 0. |])
          (Solution.get (banded 1 a (vec [| 1.; 2.; 3.; 4. |]))));
    test "it applies a 2 width + 1 times, to 0 and to its answer" (fun () ->
        let a =
          Nx.add
            (Nx.mul_s (Nx.eye f64 20) 4.)
            (Nx.diag ~k:1 (Nx.ones f64 [| 19 |]))
        in
        let s = banded 1 a (Nx.ones f64 [| 20 |]) in
        equal int32 5l (Nx.item [] (Solution.evaluations s)));
    test "256 unknowns in float16 solve r = 0, and at a zero cotangent"
      (fun () ->
        (* n² is past float16's largest float. *)
        let f r =
          Solution.get
            (Linear.solve one (Linear.banded ~width:1)
               (fun u -> Nx.mul_s u 0.1)
               r)
        in
        let zero = Nx.zeros Nx.float16 [| 256 |] in
        equal (Oracle.tensor ()) zero (f zero);
        equal (Oracle.tensor ()) zero
          (Rune.grad'
             (fun r -> Nx.sum (Nx.mul_s (f r) 0.))
             (Nx.ones Nx.float16 [| 256 |])));
    test "256 unknowns in float16 are held to the bound" (fun () ->
        (* The cube maps 0 to 0 and reads as the identity, whose solution of 10
           it takes to 1000: a miss of 16 (1000 − 10) = 15840 where the bound,
           [c n ε = 4] of [‖A‖ ‖u‖ + ‖r‖], is 4 (16 · 160 + 160) = 10880. *)
        let s =
          Linear.solve one (Linear.banded ~width:1)
            (fun u -> Nx.mul u (Nx.square u))
            (Nx.full Nx.float16 [| 256 |] 10.)
        in
        equal Oracle.status_t Stalled (Oracle.status s));
    test "an entry outside the band does not widen its bound" (fun () ->
        (* Both entries out of the band are left out, which reads as the
           identity: (1, 1, 0, 1), for (1, 1, 0, 0). *)
        let a =
          Nx.create f64 [| 4; 4 |]
            [|
              1.; 0.; 1e20; 0.; 0.; 1.; 0.; 0.; 0.; 0.; 1.; 0.; 0.; 1.; 0.; 1.;
            |]
        in
        equal Oracle.status_t Stalled
          (Oracle.status (banded 1 a (vec [| 1.; 1.; 0.; 1. |]))));
    test "a band too narrow for a misses the check" (fun () ->
        (* A pentadiagonal matrix probed as a tridiagonal one. *)
        let n = 8 in
        let a =
          Nx.add
            (Nx.mul_s (Nx.eye f64 n) 6.)
            (Nx.add
               (Nx.diag ~k:2 (Nx.ones f64 [| n - 2 |]))
               (Nx.diag ~k:(-2) (Nx.ones f64 [| n - 2 |])))
        in
        equal Oracle.status_t Stalled
          (Oracle.status (banded 1 a (Nx.ones f64 [| n |]))));
    test "a singular band ends the lane Stalled" (fun () ->
        let a =
          Nx.create f64 [| 3; 3 |] [| 1.; 1.; 0.; 1.; 1.; 0.; 0.; 0.; 1. |]
        in
        equal Oracle.status_t Stalled
          (Oracle.status (banded 1 a (vec [| 1.; 2.; 3. |]))));
    test "grad is dense's" (fun () ->
        equal
          (Oracle.tensor ~rel:1e-12 ())
          (grad_in_shift Linear.dense fixed_a fixed_r)
          (grad_in_shift (Linear.banded ~width:1) fixed_a fixed_r));
    test "compiled equals eager" (fun () ->
        Compiled.here ();
        (* Both answers meet the backward error 16 n ε of a system of condition
           below 3, so they agree to about 1e-14. *)
        let f r = Solution.get (banded 1 fixed_a r) in
        equal (Oracle.tensor ~rel:1e-13 ()) (f fixed_r) (Rune.jit' f fixed_r));
    test "lanes of a vmap solve their own systems" (fun () ->
        let first = vec [| 1.; 0.; 0. |] in
        equal (Oracle.tensor ())
          (Nx.stack
             [
               Solution.get (banded 1 fixed_a first);
               Solution.get (banded 1 fixed_a fixed_r);
             ])
          (Rune.vmap'
             (fun r -> Solution.get (banded 1 fixed_a r))
             (Nx.stack [ first; fixed_r ])));
    test "a negative width raises" (fun () ->
        raises_from "Jera.Linear.banded" (fun () -> Linear.banded ~width:(-1)));
  ]

(* Conjugate gradients *)

let cg_tests =
  [
    prop "its residual meets rel ‖r‖ + n η" spd (fun (a, r) ->
        size_covers r;
        let u = Solution.get (cg a r) in
        at_most float_exact
          ~than:(krylov_bound ~rel:1e-12 ~eta r)
          (residual a u r));
    test "in float32 its residual meets float32's bound" (fun () ->
        let a = Nx.cast Nx.float32 fixed_spd
        and r = Nx.cast Nx.float32 fixed_r in
        let u =
          Solution.get
            (Linear.solve one
               (Linear.cg ~rel:1e-5 ~budget:20 ~precondition:Fun.id)
               (product a) r)
        in
        at_most float_exact
          ~than:(krylov_bound ~rel:1e-5 ~eta:eta32 r)
          (residual a u r));
    prop "a system scaled by powers of two takes the same steps"
      (with_exponents spd) (scaled_law cg);
    prop "a right-hand side at the subnormals is solved" (at_subnormals spd)
      (subnormal_law cg);
    test "an exact preconditioner takes one step" (fun () ->
        (* A diagonal a, preconditioned by its inverse: one step, and the
           check's two. *)
        let d = vec [| 1.; 10.; 100.; 1000. |] in
        let s =
          Linear.solve one
            (Linear.cg ~rel:1e-12 ~budget:10 ~precondition:(fun v -> Nx.div v d))
            (Nx.mul d) (Nx.ones f64 [| 4 |])
        in
        equal
          (Oracle.tensor ~rel:1e-15 ())
          (Nx.div (Nx.ones f64 [| 4 |]) d)
          (Solution.get s);
        equal int32 3l (Nx.item [] (Solution.evaluations s)));
    test "r = 0 gives u = 0 with the check alone" (fun () ->
        let s = cg (Nx.eye f64 3) (Nx.zeros f64 [| 3 |]) in
        equal (Oracle.tensor ()) (Nx.zeros f64 [| 3 |]) (Solution.get s);
        equal int32 2l (Nx.item [] (Solution.evaluations s)));
    cases ~id:fst "a direction of non-positive curvature ends the lane Stalled"
      [
        ("−I", Nx.neg (Nx.eye f64 3));
        (* pᵀ a p = 0 for every p in the plane the rotation turns. *)
        ( "a rotation",
          Nx.create f64 [| 3; 3 |] [| 0.; 1.; 0.; -1.; 0.; 0.; 0.; 0.; 1. |] );
      ]
      (fun (_, a) ->
        equal Oracle.status_t Stalled
          (Oracle.status (cg a (vec [| 1.; 2.; 0. |]))));
    test "a spent budget ends the lane Budget_spent" (fun () ->
        let a = Nx.diag (vec [| 1.; 2.; 3.; 4.; 5. |]) in
        let s =
          Linear.solve one
            (Linear.cg ~rel:1e-12 ~budget:2 ~precondition:Fun.id)
            (product a) (Nx.ones f64 [| 5 |])
        in
        equal Oracle.status_t Budget_spent (Oracle.status s);
        equal int32 4l (Nx.item [] (Solution.evaluations s)));
    test "grad is dense's" (fun () ->
        (* cg's forward and transposed solves each meet rel 1e-13 of a system of
           condition below 50, so its gradient is within about 1e-11 of
           dense's. *)
        equal
          (Oracle.tensor ~rel:2e-11 ())
          (grad_in_shift Linear.dense fixed_spd fixed_r)
          (grad_in_shift
             (Linear.cg ~rel:1e-13 ~budget:50 ~precondition:Fun.id)
             fixed_spd fixed_r));
    test "compiled equals eager" (fun () ->
        Compiled.here ();
        (* Both answers meet rel 1e-12 of a system of condition below 50, so
           they agree to about 1e-10. *)
        let f r = Solution.get (cg fixed_spd r) in
        equal (Oracle.tensor ~rel:1e-10 ()) (f fixed_r) (Rune.jit' f fixed_r));
    test "lanes of a vmap stop on their own" (fun () ->
        (* The first lane's r is zero and needs no step. *)
        let zero = Nx.zeros f64 [| 3 |] in
        equal (Oracle.tensor ())
          (Nx.stack [ zero; Solution.get (cg fixed_spd fixed_r) ])
          (Rune.vmap'
             (fun r -> Solution.get (cg fixed_spd r))
             (Nx.stack [ zero; fixed_r ])));
    cases ~id:fst "raises on rel outside (0, 1) or a budget below 1"
      [
        ("rel 0", (0., 10));
        ("rel 1", (1., 10));
        ("rel nan", (nan, 10));
        ("budget 0", (1e-6, 0));
      ]
      (fun (_, (rel, budget)) ->
        raises_from "Jera.Linear.cg" (fun () ->
            Linear.cg ~rel ~budget ~precondition:Fun.id));
  ]

(* GMRES *)

let gmres_tests =
  [
    prop "its residual meets rel ‖r‖ + n η" system (fun (a, r) ->
        size_covers r;
        cover "more unknowns than a cycle's steps" (Nx.dim 0 r > 4);
        let u = Solution.get (gmres ~restart:4 a r) in
        at_most float_exact
          ~than:(krylov_bound ~rel:1e-12 ~eta r)
          (residual a u r));
    test "in float32 its residual meets float32's bound" (fun () ->
        let a = Nx.cast Nx.float32 fixed_a and r = Nx.cast Nx.float32 fixed_r in
        let u =
          Solution.get
            (Linear.solve one
               (Linear.gmres ~restart:3 ~rel:1e-5 ~budget:30
                  ~precondition:Fun.id)
               (product a) r)
        in
        at_most float_exact
          ~than:(krylov_bound ~rel:1e-5 ~eta:eta32 r)
          (residual a u r));
    prop "a system scaled by powers of two takes the same steps"
      (with_exponents system)
      (scaled_law (gmres ~restart:9));
    prop "a right-hand side at the subnormals is solved" (at_subnormals system)
      (subnormal_law (gmres ~restart:9));
    test "a cycle as long as the system solves it" (fun () ->
        (* The Krylov space of n steps holds the solution: the product of 0, one
           cycle of n products, and the residual's. *)
        let a =
          Nx.create f64 [| 4; 4 |]
            [|
              4.; 1.; 0.; 2.; -1.; 5.; 1.; 0.; 0.; 2.; 6.; 1.; 1.; 0.; -1.; 3.;
            |]
        in
        let r = vec [| 1.; 2.; 3.; 4. |] in
        let s = gmres ~restart:4 a r in
        equal (Oracle.tensor ~rel:1e-12 ()) (Nx.solve a r) (Solution.get s);
        equal int32 6l (Nx.item [] (Solution.evaluations s)));
    test "it solves a rotation, which is indefinite" (fun () ->
        let a = Nx.create f64 [| 2; 2 |] [| 0.; 1.; -1.; 0. |] in
        let r = vec [| 1.; 2. |] in
        equal
          (Oracle.tensor ~rel:1e-14 ~abs:1e-15 ())
          (Nx.solve a r)
          (Solution.get (gmres ~restart:2 a r)));
    test "an exact preconditioner takes one step" (fun () ->
        let a = Nx.create f64 [| 2; 2 |] [| 3.; 1.; 1.; 2. |] in
        let r = vec [| 1.; 1. |] in
        let s =
          Linear.solve one
            (Linear.gmres ~restart:1 ~rel:1e-12 ~budget:1
               ~precondition:(Nx.matmul (Nx.inv a)))
            (product a) r
        in
        equal (Oracle.tensor ~rel:1e-14 ()) (Nx.solve a r) (Solution.get s);
        equal int32 3l (Nx.item [] (Solution.evaluations s)));
    test "r = 0 gives u = 0 with the check alone" (fun () ->
        let s = gmres ~restart:3 (Nx.eye f64 3) (Nx.zeros f64 [| 3 |]) in
        equal (Oracle.tensor ()) (Nx.zeros f64 [| 3 |]) (Solution.get s);
        equal int32 1l (Nx.item [] (Solution.evaluations s)));
    test "a spent budget ends the lane Budget_spent" (fun () ->
        let a = Nx.diag (vec [| 1.; 2.; 3.; 4.; 5. |]) in
        let s =
          Linear.solve one
            (Linear.gmres ~restart:1 ~rel:1e-12 ~budget:2 ~precondition:Fun.id)
            (product a) (Nx.ones f64 [| 5 |])
        in
        equal Oracle.status_t Budget_spent (Oracle.status s);
        equal int32 5l (Nx.item [] (Solution.evaluations s)));
    test "grad is dense's" (fun () ->
        (* Both derivatives solve a system of condition below 3 to rel 1e-13 or
           better. *)
        equal
          (Oracle.tensor ~rel:1e-12 ())
          (grad_in_shift Linear.dense fixed_a fixed_r)
          (grad_in_shift
             (Linear.gmres ~restart:3 ~rel:1e-13 ~budget:30 ~precondition:Fun.id)
             fixed_a fixed_r));
    test "compiled equals eager" (fun () ->
        Compiled.here ();
        (* Both answers meet rel 1e-12 of a system of condition below 3. *)
        let f r = Solution.get (gmres ~restart:2 fixed_a r) in
        equal (Oracle.tensor ~rel:1e-11 ()) (f fixed_r) (Rune.jit' f fixed_r));
    test "lanes of a vmap stop on their own" (fun () ->
        let zero = Nx.zeros f64 [| 3 |] in
        equal (Oracle.tensor ())
          (Nx.stack [ zero; Solution.get (gmres ~restart:2 fixed_a fixed_r) ])
          (Rune.vmap'
             (fun r -> Solution.get (gmres ~restart:2 fixed_a r))
             (Nx.stack [ zero; fixed_r ])));
    cases ~id:fst
      "raises on a restart below 1, a budget below it, or rel outside (0, 1)"
      [
        ("restart 0", (0, 10, 1e-6));
        ("budget 3, restart 4", (4, 3, 1e-6));
        ("rel 1", (4, 10, 1.));
      ]
      (fun (_, (restart, budget, rel)) ->
        raises_from "Jera.Linear.gmres" (fun () ->
            Linear.gmres ~restart ~rel ~budget ~precondition:Fun.id));
  ]

(* Solve *)

let solvers =
  [
    ("dense", Linear.dense);
    ("banded", Linear.banded ~width:1);
    ("cg", Linear.cg ~rel:1e-12 ~budget:10 ~precondition:Fun.id);
    ("gmres", Linear.gmres ~restart:2 ~rel:1e-12 ~budget:10 ~precondition:Fun.id);
  ]

let symmetric = Nx.create f64 [| 2; 2 |] [| 4.; 1.; 1.; 3. |]

(* The solvers that read the matrix of a. *)
let direct = List.filter (fun (n, _) -> n = "dense" || n = "banded") solvers

(* Affine operators at a right-hand side, each with a wrong answer that a bound
   on the residual admits: a large column or row hides the constant, or the
   subnormals round the system. *)
let affine_systems =
  let system name scale shift r =
    let scale = vec scale and shift = vec shift in
    (name, ((fun u -> Nx.add (Nx.mul scale u) shift), vec r))
  in
  [
    system "u + 1.5 at 12" [| 1. |] [| 1.5 |] [| 12. |];
    system "u + 1.5 at 0" [| 1. |] [| 1.5 |] [| 0. |];
    system "u + 1.5 at 1.5 2⁻¹⁰⁰⁰" [| 1. |] [| 1.5 |] [| 0x1.8p-1000 |];
    system "0.5 u + 0.75 at 1.5 2⁻¹⁰⁰⁰" [| 0.5 |] [| 0.75 |] [| 0x1.8p-1000 |];
    system "a column of 1e20" [| 1.; 1e20 |] [| 1.; 0. |] [| 3.; 0. |];
    system "a column of 1e200" [| 1.; 1e200 |] [| 1.; 0. |] [| 1e150; 0. |];
    system "a row of 1e20" [| 1e20; 1. |] [| 0.; 1. |] [| 1e20; 3. |];
  ]

(* The iterative of the {!solvers}, whose scale the tests below reach. *)
let krylov = List.filter (fun (n, _) -> n = "cg" || n = "gmres") solvers

let solve_tests =
  [
    cases
      ~id:(fun ((n, _), (i, j)) -> Printf.sprintf "%s, 2^%d u = 2^%d" n i j)
      "an answer the subnormals round reports its own error"
      (List.concat_map
         (fun s -> List.map (fun e -> (s, e)) [ (1000, -80); (1000, -1000) ])
         krylov)
      (fun ((_, solver), (i, j)) ->
        (* u is 2^(j − i), 0 in the floats: its residual is all of r, and fails
           an r above the subnormals' reach. *)
        let a = vec [| Float.ldexp 1. i |] and r = vec [| Float.ldexp 1. j |] in
        let s = Linear.solve one solver (Nx.mul a) r in
        equal (Oracle.tensor ()) (vec [| 0. |]) (Solution.best s);
        equal (Oracle.tensor ()) r (Solution.error s);
        if j = -80 then not_equal Oracle.status_t Converged (Oracle.status s));
    cases
      ~id:(fun ((n, _), e) -> Printf.sprintf "%s, r by 2^%d" n e)
      "compiled equals eager at the ends of the floats"
      (List.concat_map
         (fun s -> List.map (fun e -> (s, e)) [ -1060; -600; 600 ])
         krylov)
      (fun ((_, solver), e) ->
        Compiled.here ();
        (* Both answers meet rel 1e-12 of a system of condition below 3, and at
           the subnormals each is within η / 2 of its solution. *)
        let f r =
          Solution.get (Linear.solve one solver (product symmetric) r)
        in
        let r = ldexp (vec [| 1.; 2. |]) e in
        equal (Oracle.tensor ~rel:1e-11 ~abs:eta ()) (f r) (Rune.jit' f r));
    test "a structure's float tensors are one vector" (fun () ->
        (* The system [[2, 1], [1, 3]] (p, q) = (3, 5) over a pair, solved by
           (0.8, 1.4); its error has the pair's structure. *)
        let a (p, q) =
          ( Nx.add (Nx.mul_s p 2.) (Nx.reshape [| 1 |] q),
            Nx.add (Nx.reshape [||] p) (Nx.mul_s q 3.) )
        in
        let pair = Nx.Ptree.(pair tensor tensor) in
        let s = Linear.solve pair Linear.dense a (vec [| 3. |], scalar 5.) in
        equal
          (Oracle.structure ~rel:1e-14 pair)
          (vec [| 0.8 |], scalar 1.4)
          (Solution.get s);
        let ap, aq = a (Solution.get s) in
        equal (Oracle.structure pair)
          (Nx.abs (Nx.sub_s ap 3.), Nx.abs (Nx.sub_s aq 5.))
          (Solution.error s));
    test "a tensor of another dtype is carried from r" (fun () ->
        let a (u, k) = (Nx.mul_s u 2., k) in
        let u, k =
          Solution.get
            (Linear.solve
               Nx.Ptree.(pair tensor tensor)
               Linear.dense a
               (vec [| 4.; 6. |], Nx.scalar Nx.int32 7l))
        in
        equal (Oracle.tensor ()) (vec [| 2.; 3. |]) u;
        equal (Oracle.tensor ()) (Nx.scalar Nx.int32 7l) k);
    cases ~id:fst "a solution past the largest float ends the lane Stalled"
      solvers (fun (_, solver) ->
        (* u = 2¹⁰⁰⁰ / 2⁻¹⁰⁰, whose system scaled near 1 has a solution. *)
        let s =
          Linear.solve one solver
            (fun u -> Nx.mul_s u (Float.ldexp 1. (-100)))
            (vec [| Float.ldexp 1. 1000; 0. |])
        in
        equal Oracle.status_t Stalled (Oracle.status s));
    cases
      ~id:(fun ((n, _), (system, _)) -> Printf.sprintf "%s, %s" n system)
      "an affine a ends the lane Stalled"
      (List.concat_map
         (fun s -> List.map (fun a -> (s, a)) affine_systems)
         solvers)
      (fun ((_, solver), (_, (a, r))) ->
        equal Oracle.status_t Stalled
          (Oracle.status (Linear.solve one solver a r)));
    cases ~id:fst "a solution whose bound is past the largest float is one"
      direct (fun (_, solver) ->
        (* |A| |u| = 1e350. *)
        let r = vec [| 1e150; 0. |] in
        equal
          (Oracle.tensor ~rel:1e-15 ())
          r
          (Solution.get
             (Linear.solve one solver (Nx.mul (vec [| 1.; 1e200 |])) r)));
    cases
      ~id:(fun ((n, _), size) -> Printf.sprintf "%s, a column of %g" n size)
      "an a applied as a product Bᵀ (B v) is solved"
      (List.concat_map
         (fun s -> List.map (fun e -> (s, e)) [ 1e-3; 1e-6 ])
         direct)
      (fun ((_, solver), size) ->
        (* B's columns are orthogonal, so BᵀB is diag(4, 30 size²), whose second
           row the product rounds by [ε size]. *)
        let b =
          Nx.stack ~axis:1
            [
              Nx.ones f64 [| 4 |];
              vec (Array.map (( *. ) size) [| -4.; -1.; 2.; 3. |]);
            ]
        in
        let bt = Nx.transpose b in
        let gram v = Nx.matmul bt (Nx.matmul b v) in
        let r = Nx.matmul bt (vec [| -1.55; -0.45; 0.35; 1.65 |]) in
        equal
          (Oracle.tensor ~rel:1e-8 ~abs:1e-8 ())
          (vec [| 0.; 0.41 /. size |])
          (Solution.get (Linear.solve one solver gram r)));
    cases ~id:fst "a factor past the largest float ends the lane Stalled" direct
      (fun (_, solver) ->
        (* The second pivot, 2e308, is infinite, and gives (1e-8, 0) where the
           solution is (0, 1e-8). The norm of the matrix is past the largest
           float as well. *)
        let a = Nx.create f64 [| 2; 2 |] [| 1e308; 1e308; -1e308; 1e308 |] in
        equal Oracle.status_t Stalled
          (Oracle.status
             (Linear.solve one solver (product a) (vec [| 1e300; 1e300 |]))));
    cases ~id:fst "a matrix whose norm is past the largest float is solved"
      direct (fun (_, solver) ->
        let r = vec [| 1e300; 1e300 |] in
        equal
          (Oracle.tensor ~rel:1e-15 ())
          (Nx.div_s r 1.5e308)
          (Solution.get
             (Linear.solve one solver (fun u -> Nx.mul_s u 1.5e308) r)));
    cases ~id:fst "r = 0 gives u = 0 in float32"
      [
        ("dense", Linear.dense);
        ("banded", Linear.banded ~width:1);
        ("cg", Linear.cg ~rel:1e-6 ~budget:10 ~precondition:Fun.id);
        ( "gmres",
          Linear.gmres ~restart:2 ~rel:1e-6 ~budget:10 ~precondition:Fun.id );
      ]
      (fun (_, solver) ->
        (* Where the device flushes subnormals, the bound is 0 as well. *)
        let r = Nx.zeros Nx.float32 [| 2 |] in
        let s = Linear.solve one solver (fun u -> Nx.mul_s u 2.) r in
        equal (Oracle.tensor ()) r (Solution.get s));
    test "a singular system ends the lane Stalled" (fun () ->
        let a = Nx.create f64 [| 2; 2 |] [| 1.; 2.; 2.; 4. |] in
        equal Oracle.status_t Stalled
          (Oracle.status (dense a (vec [| 1.; 1. |]))));
    cases ~id:fst "a system of no unknowns applies a once, to check" solvers
      (fun (_, solver) ->
        let s = Linear.solve one solver (fun u -> Nx.mul_s u 2.) (vec [||]) in
        equal Oracle.status_t Converged (Oracle.status s);
        equal int32 1l (Nx.item [] (Solution.evaluations s)));
    cases ~id:fst "a non-finite r ends the lane Not_finite" solvers
      (fun (_, solver) ->
        let s =
          Linear.solve one solver (product fixed_spd) (vec [| 1.; nan; 2. |])
        in
        equal Oracle.status_t Not_finite (Oracle.status s));
    cases ~id:fst "a right-hand side near the largest float is solved" solvers
      (fun (_, solver) ->
        (* The norm of r is past the largest float. An answer an ulp off still
           has a finite product, which at the largest float itself it has
           not. *)
        let top = 0.9 *. Float.max_float in
        let r = vec [| top; -.top |] in
        let s = Linear.solve one solver (fun u -> Nx.mul_s u 2.) r in
        equal (Oracle.tensor ~rel:1e-15 ()) (Nx.div_s r 2.) (Solution.get s));
    test "gmres past a finite a's first product ends the lane Not_finite"
      (fun () ->
        (* [a 0 = 0], and the first product's sum is past the largest float. *)
        let a = Nx.create f64 [| 2; 2 |] [| 1.5e308; 1.5e308; 0.; 1. |] in
        equal Oracle.status_t Not_finite
          (Oracle.status (gmres ~restart:2 a (vec [| 1.; 1. |]))));
    cases ~id:fst "a non-finite product of a ends the lane Not_finite" solvers
      (fun (_, solver) ->
        let s =
          Linear.solve one solver (fun u -> Nx.mul_s u infinity) fixed_r
        in
        equal Oracle.status_t Not_finite (Oracle.status s));
    test "a derivative whose solve misses its bound raises" (fun () ->
        (* cg on a non-symmetric a: r = (1, 0), an eigenvector, converges in one
           step, but reverse mode solves aᵀ v = 1, which two steps of cg do
           not. *)
        let a = Nx.create f64 [| 2; 2 |] [| 1.; 1.; 0.; 2. |] in
        let solve r =
          Linear.solve one
            (Linear.cg ~rel:1e-12 ~budget:2 ~precondition:Fun.id)
            (product a) r
        in
        let r = vec [| 1.; 0. |] in
        equal Oracle.status_t Converged (Oracle.status (solve r));
        raises_from "Jera.Linear.solve" (fun () ->
            Rune.grad' (fun r -> Nx.sum (Solution.get (solve r))) r));
    test "float tensors of two dtypes raise" (fun () ->
        raises_from "Jera.Linear.solve" (fun () ->
            Linear.solve
              Nx.Ptree.(pair tensor tensor)
              Linear.dense Fun.id
              (vec [| 1. |], Nx.ones Nx.float32 [| 1 |])));
    test "an a of another shape raises" (fun () ->
        raises_from "Jera.Linear.solve" (fun () ->
            Linear.solve one Linear.dense
              (fun u -> Nx.concatenate ~axis:0 [ u; u ])
              (vec [| 1. |])));
    test "a precondition of another shape raises" (fun () ->
        raises_from "Jera.Linear.solve" (fun () ->
            Linear.solve one
              (Linear.cg ~rel:1e-12 ~budget:10 ~precondition:(fun u ->
                   Nx.concatenate ~axis:0 [ u; u ]))
              (product fixed_spd) fixed_r));
    test "an r that holds no tensor raises" (fun () ->
        raises_from "Jera.Linear.solve" (fun () ->
            Linear.solve Nx.Ptree.unit Linear.dense Fun.id ()));
  ]

let () =
  exit
    (run "Jera.Linear"
       [
         group "dense" dense_tests;
         group "banded" banded_tests;
         group "cg" cg_tests;
         group "gmres" gmres_tests;
         group "solve" solve_tests;
       ])
