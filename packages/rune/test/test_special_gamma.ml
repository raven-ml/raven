(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* The derivatives of nx's incomplete gamma, its log odds and its quantiles,
   against goldens of their exact values. *)

open Windtrap
open Special

(* The derivative of [b] in its first argument, or its second. *)
let d_first { b } = { b = (fun a x -> Rune.grad' (fun a -> Nx.sum (b a x)) a) }
let d_second { b } = { b = (fun a x -> Rune.grad' (fun x -> Nx.sum (b a x)) x) }

(* [b]'s partials [first] and [second], each with its bound, as [compiled]
   reads them. *)
let partials2 (first, bound1) (second, bound2) { b } compiled =
  let eager d = { f = (fun a -> d.b a.(0) a.(1)) } in
  [
    partial first ~bound:bound1
      ~eager:(eager (d_first { b }))
      (compiled.golden first);
    partial second ~bound:bound2
      ~eager:(eager (d_second { b }))
      (compiled.golden second);
  ]

(* In [x], 16 times the function's own bound. *)
let linear_in_x = everywhere (Inverse (64, 512))

(* The gradients of [names] = [n1; n2]'s functions of a shape and a variable,
   compiled as one program: their partials, in the shape and the variable, are
   [names]'. *)
let pair_grads names { b = first } { b = second } =
  let g v =
    let s = Nx.Ptree.(pair tensor tensor) in
    let grad b = Rune.grad s (fun (a, x) -> Nx.sum (b a x)) in
    let (ga, gx), (ha, hx) =
      Rune.jit
        Nx.Ptree.(s @-> returns (pair s s))
        (fun p -> (grad first p, grad second p))
        (v.(0), v.(1))
    in
    [| ga; gx; ha; hx |]
  in
  joint names { g }

let tail_grads =
  pair_grads
    [ "gammainc_a"; "gammainc_x"; "gammaincc_a"; "gammaincc_x" ]
    { b = Nx.gammainc } { b = Nx.gammaincc }

let odds_grads =
  pair_grads
    [
      "logit_gammainc_a";
      "logit_gammainc_x";
      "logit_gammaincinv_a";
      "logit_gammaincinv_h";
    ]
    { b = Nx.logit_gammainc }
    { b = Nx.logit_gammaincinv }

(* The gamma quantile's second derivative in [p]. *)
let quantile_pp a p =
  Rune.grad'
    (fun p -> Nx.sum (Rune.grad' (fun p -> Nx.sum (Nx.gammaincinv a p)) p))
    p

(* The gamma quantile's partials and its second derivative in [p], compiled as
   one program, which computes the quantile once for the three. *)
let quantile_grads =
  let g v =
    let s = Nx.Ptree.(pair tensor tensor) in
    let (ga, gp), gpp =
      Rune.jit
        Nx.Ptree.(s @-> returns (pair s tensor))
        (fun (a, p) ->
          ( Rune.grad s (fun (a, p) -> Nx.sum (Nx.gammaincinv a p)) (a, p),
            quantile_pp a p ))
        (v.(0), v.(1))
    in
    [| ga; gp; gpp |]
  in
  joint [ "gammaincinv_a"; "gammaincinv_p"; "gammaincinv_pp" ] { g }

(* The slope of the lower tail far below its mean, [log P = a log x - log Γ(a +
   1) - x a / (a + 1) + ...]: the log odds' is [a / x] in [x] and [log x - ψ(a +
   1)] in [a], here where [x] is so small that the series' terms underflow. *)
let gamma_far_slopes =
  Windtrap.cases "the log odds' slopes far below the mean"
    ~id:(fun (a, x, _) -> Printf.sprintf "(%h, %h)" a x)
    [
      (1e5, 1e-300, 0x1.7069ed268444fp+3);
      (0x1p20, 1e-300, 0x1.bb9d3ceb8c840p+3);
      (0x1p20, 0x1p-1000, 0x1.bb9d3ceb8c840p+3);
      (1e3, 1e-303, 0x1.ba20da666ef57p+2);
    ]
    (fun (a, x, digamma) ->
      let ga, gx =
        Rune.grad
          Nx.Ptree.(pair tensor tensor)
          (fun (a, x) -> Nx.logit_gammainc a x)
          (Nx.scalar Nx.float64 a, Nx.scalar Nx.float64 x)
      in
      let tol = float_rel ~rel:0x1p-40 ~abs:0. in
      equal ~msg:"in x" tol (a /. x) (Nx.item [] gx);
      equal ~msg:"in a" tol (Stdlib.log x -. digamma) (Nx.item [] ga))

(* At a shape so small that the quantile underflows, [log P = a log x - log Γ(a
   + 1)], so that [log x]'s slope in the log odds is [(1 - p) / a]. An ulp of
   [log x] there is more than 1. *)
let quantile_tiny_shape =
  let slope (type b) (dt : (float, b) Nx.dtype) ~rel a =
    let a = Nx.scalar dt a in
    List.iter
      (fun h ->
        let g = Rune.grad' (Nx.logit_gammaincinv a) (Nx.scalar dt h) in
        let q = 1. /. (1. +. Stdlib.exp h) in
        equal (float_rel ~rel ~abs:0.) (q /. Nx.item [] a) (Nx.item [] g))
      [ -3.; 0.1; 2. ]
  in
  test "the quantile's slope at tiny shapes" (fun () ->
      List.iter (slope Nx.float32 ~rel:0x1p-15) [ 1e-8; 1e-14; 1e-30 ];
      List.iter (slope Nx.float64 ~rel:0x1p-44) [ 1e-14; 1e-17; 1e-30 ])

(* At float16 [x / a] falls below the least normal float from [x = 1/16] at [a =
   1000], where a compiled kernel may flush it to 0. *)
let gamma_far_float16 =
  test "a compiled float16 keeps the log odds far below the mean" (fun () ->
      Rune_support.Compiled.here ();
      let xs = [| 0x1p-3; 0x1p-6; 0x1p-12; 0x1p-20; 0x1p-24 |] in
      let odds (type b) (dt : (float, b) Nx.dtype) run =
        let x = Nx.create dt [| 5 |] xs in
        run (fun x -> Nx.logit_gammainc (Nx.full_like x 1000.) x) x
      in
      let exact = odds Nx.float64 (fun f x -> f x) in
      equal
        (array (float_rel ~rel:0x1p-10 ~abs:0.))
        (Nx.to_array exact)
        (read (odds Nx.float16 (fun f x -> Rune.jit' f x))))

let incomplete_gamma_derivatives =
  (* Read in the smaller tail [m = min (p, 1 - p)], as the scale's [κ] is. *)
  let gammaincinv_p args =
    let p = args.(1) in
    Inverse (64, 16 * int_of_float (log_ulps 16 (Float.min p (1. -. p))))
  in
  let inverse_a = everywhere (Relative (0x1p-40, 0x1p-16)) in
  group "incomplete gamma derivatives"
    (List.concat
       [
         partials2 ("gammainc_a", in_a)
           ("gammainc_x", linear_in_x)
           { b = Nx.gammainc } tail_grads;
         partials2 ("gammaincc_a", in_a)
           ("gammaincc_x", linear_in_x)
           { b = Nx.gammaincc } tail_grads;
         partials2 ("logit_gammainc_a", in_a)
           ("logit_gammainc_x", everywhere (Ulps 64))
           { b = Nx.logit_gammainc } odds_grads;
         partials2
           ("logit_gammaincinv_a", in_shape)
           ("logit_gammaincinv_h", in_odds)
           { b = Nx.logit_gammaincinv }
           odds_grads;
         partials2
           ("gammaincinv_a", inverse_a)
           ("gammaincinv_p", gammaincinv_p)
           { b = Nx.gammaincinv } quantile_grads;
       ])

(* The gamma's quantile's second derivative in [p] is [-f'(x) / f(x)^3 = -((a -
   1) / x - 1) / f(x)^2], [f] the density. rune.mli holds it to within about
   [√ε] of its terms' magnitudes, [|a - 1| / x] and [1] over [f(x)^2] and the
   loss it states, [1 / x] over [f(x)^2], which [p] entering through [log m]
   cancels: here within [√ε] of them at both dtypes, eagerly and compiled, at
   shapes up to [2^20] and tails down to [1e-300], compiled by the run of the
   quantile's partials. *)
let gamma_inverse_second =
  partial "gammaincinv_pp"
    ~bound:
      (everywhere (Relative_scaled (Float.sqrt 0x1p-52, Float.sqrt 0x1p-23)))
    ~eager:{ f = (fun v -> quantile_pp v.(0) v.(1)) }
    (quantile_grads.golden "gammaincinv_pp")

let () =
  exit
    (run "rune special gamma"
       [
         incomplete_gamma_derivatives;
         quantile_tiny_shape;
         gamma_far_slopes;
         gamma_far_float16;
         gamma_inverse_second;
       ])
