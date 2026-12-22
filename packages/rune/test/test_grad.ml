(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Rune.grad, Rune.vjp and their forms: the adjoint law against forward mode for
   every operation, real and complex in the unconjugated pairing, and the
   gradient as the pullback through the pairing; reverse mode at kinks against
   forward mode; the conventions' values; the interface and its errors;
   differentiation on two domains; grad of jit and jit of grad; the values a
   tape keeps. *)

open Windtrap
open Rune_support
open Cases
open Witness

let numel = Operand.numel

(* A cotangent in [-1, 1] for [n] elements, spread from [seed]. *)
let spread seed n =
  Array.init n (fun k -> Float.sin ((Float.of_int k *. 2.3) +. seed))

let sum_abs a = Array.fold_left (fun s x -> s +. Float.abs x) 0. a
let finite a = Array.for_all Float.is_finite a

(* [<w, J v> = <Jᵀ w, v>], from the terms of each side, within [2^-40] of their
   magnitudes and of [size], the magnitude of the products of operands that [J
   v] may cancel: float64's rounding of a few hundred terms. *)
let adjoint ~msg ~size wjv jtwv =
  if finite wjv && finite jtwv then
    let lhs = Array.fold_left ( +. ) 0. wjv
    and rhs = Array.fold_left ( +. ) 0. jtwv in
    let scale = sum_abs wjv +. sum_abs jtwv +. size in
    at_most ~msg float_exact
      ~than:((0x1p-40 *. scale) +. 0x1p-1000)
      (Float.abs (lhs -. rhs))

(* Whether a derivative is a value of its own: C order from the start of its
   memory. *)
let fresh ~msg x =
  let layout = (Nx.Prim.form x).layout in
  equal ~msg (pair bool int) (true, 0)
    (L.is_contiguous layout, fst (L.span layout))

(* The adjoint law *)

(* The pullback of [w] pairs with a tangent as [w] pairs with the tangent's
   image, and so does the gradient of [<w, f x>], the pullback of one through
   the pairing. *)
let adjoint_law c (s, xs, ts) =
  if c.empty then cover "a zero-size shape" (numel s = 0);
  cover "a shape of several elements" (numel s > 1);
  let x = Nx.create f64 s xs and t = Nx.create f64 s ts in
  let y, jv = Rune.jvp' c.f x t in
  let y', pullback = Rune.vjp' c.f x in
  equal ~msg:"primal" bits_t (bits y) (bits y');
  let seed = Array.fold_left ( +. ) 0.5 ts in
  let w = Nx.create f64 (Nx.shape y) (spread seed (Nx.numel y)) in
  let jtw = pullback w in
  equal ~msg:"cotangent shape" (array int) s (Nx.shape jtw);
  fresh ~msg:"the pullback's result is fresh" jtw;
  let big = Array.fold_left (fun m x -> Float.max m (Float.abs x)) 0. xs in
  let size = sum_abs (Nx.to_array w) *. sum_abs ts *. ((1. +. big) ** 2.) in
  let wjv = Nx.to_array (Nx.mul w jv) in
  adjoint ~msg:"<w, J v> = <Jᵀ w, v>" ~size wjv (Nx.to_array (Nx.mul jtw t));
  let g = Rune.grad' (fun x -> Nx.sum (Nx.mul w (c.f x))) x in
  fresh ~msg:"the gradient is fresh" g;
  adjoint ~msg:"<w, J v> = <grad <w, f>, v>" ~size wjv
    (Nx.to_array (Nx.mul g t))

(* On complex values, [Re Σ w (J v) = Re Σ (Jᵀ w) v], unconjugated, and the
   gradient of [Re <w, f z>], [∂/∂x - i ∂/∂y], pairs with [v] alike. *)
let complex_law c (input, f) (s, xs, ts) =
  if c.empty then cover "a zero-size shape" (numel s = 0);
  cover "a shape of several elements" (numel s > 1);
  let z = input (Nx.create f64 s xs) and t = input (Nx.create f64 s ts) in
  let y, jv = Rune.jvp' f z t in
  let _, pullback = Rune.vjp' f z in
  let seed = Array.fold_left ( +. ) 0.5 ts in
  let n = Nx.numel y in
  let w =
    Nx.complex c128
      ~re:(Nx.create f64 (Nx.shape y) (spread seed n))
      ~im:(Nx.create f64 (Nx.shape y) (spread (seed +. 1.) n))
  in
  let jtw = pullback w in
  let re x = Nx.to_array (Nx.real f64 x) in
  let big = Array.fold_left (fun m x -> Float.max m (Float.abs x)) 0. xs in
  let size =
    (sum_abs (re w) +. sum_abs (Nx.to_array (Nx.imag f64 w)))
    *. sum_abs ts
    *. ((1. +. big) ** 2.)
  in
  let wjv = re (Nx.mul w jv) in
  adjoint ~msg:"Re <w, J v> = Re <Jᵀ w, v>" ~size wjv (re (Nx.mul jtw t));
  let g = Rune.grad' (fun z -> Nx.sum (Nx.real f64 (Nx.mul w (f z)))) z in
  adjoint ~msg:"Re <w, J v> = Re <grad Re <w, f>, v>" ~size wjv
    (re (Nx.mul g t))

let adjoint_props =
  List.map
    (fun c -> prop c.name (gen c) (adjoint_law c))
    (real_cases @ contract_cases @ factor_cases @ complex_cases
   @ complex_factor_cases)

let complex_props =
  List.filter_map
    (fun c -> Option.map (fun z -> prop c.name (gen c) (complex_law c z)) c.z)
    (complex_cases @ complex_factor_cases)

(* Kinks

   At ties and zeros, where an operation has no derivative, reverse mode takes
   the transposes of the tangents the Kinks rules give, so [jacrev'] is
   [jacfwd'] element by element, within the rounding of the two modes'
   arithmetic. The cases are those whose other laws draw values spaced away from
   their kinks. *)

let ties xs =
  let n = Array.length xs in
  let rec go i j =
    if i >= n then false
    else if j >= n then go (i + 1) (i + 2)
    else xs.(i) = xs.(j) || go i (j + 1)
  in
  go 0 1

let kink_law c (s, xs, _) =
  cover "operands that tie" (ties xs);
  cover "a zero" (Array.exists (fun x -> x = 0.) xs);
  let x = Nx.create f64 s xs in
  let fwd = Rune.jacfwd' c.f x and rev = Rune.jacrev' c.f x in
  equal ~msg:"shape" (array int) (Nx.shape fwd) (Nx.shape rev);
  equal ~msg:"jacrev' is jacfwd'"
    (array (float 1e-12))
    (Nx.to_array fwd) (Nx.to_array rev)

let kink_props =
  List.filter_map
    (fun c ->
      match c.values with
      | Spaced _ ->
          Some (prop c.name (gen { c with values = Kinks }) (kink_law c))
      | Uniform _ | Zeros _ | Kinks | Ties _ -> None)
    real_cases

(* Finite gradients

   A composed function selects among arms by [where], and an arm may be
   singular where it is not selected; its zero cotangent must not turn the
   gradient NaN there. Over every tuple of a grid of each function's
   boundaries, wherever forward mode's tangent along an operand is finite at
   operands other than NaN, so is the gradient along it; the adjoint law
   checks its value on each domain. lbeta and the incomplete gamma functions
   and their inverses are left out: their gradients are still NaN at some of
   these points. *)

type 's ft = (float, 's, Nx.host) Nx.t

type composed =
  | One of { fname : string; f1 : 's. 's ft -> 's ft }
  | Two of { fname : string; f2 : 's. 's ft -> 's ft -> 's ft }
  | Three of { fname : string; f3 : 's. 's ft -> 's ft -> 's ft -> 's ft }

let fname = function One c -> c.fname | Two c -> c.fname | Three c -> c.fname
let arity = function One _ -> 1 | Two _ -> 2 | Three _ -> 3

let apply (type s) c (rows : s ft list) : s ft =
  match (c, rows) with
  | One c, [ x ] -> c.f1 x
  | Two c, [ x; y ] -> c.f2 x y
  | Three c, [ x; y; z ] -> c.f3 x y z
  | _ -> invalid_arg "apply"

let composed =
  [
    One { fname = "rsqrt"; f1 = Nx.rsqrt };
    One { fname = "log10"; f1 = Nx.log10 };
    One { fname = "sinc"; f1 = Nx.sinc };
    One { fname = "asinh"; f1 = Nx.asinh };
    One { fname = "acosh"; f1 = Nx.acosh };
    One { fname = "atanh"; f1 = Nx.atanh };
    One { fname = "erfc"; f1 = Nx.erfc };
    One { fname = "erfinv"; f1 = Nx.erfinv };
    One { fname = "ndtr"; f1 = Nx.ndtr };
    One { fname = "log_ndtr"; f1 = Nx.log_ndtr };
    One { fname = "ndtri"; f1 = Nx.ndtri };
    One { fname = "logit_ndtr"; f1 = Nx.logit_ndtr };
    One { fname = "logit_ndtri"; f1 = Nx.logit_ndtri };
    One { fname = "i0e"; f1 = Nx.i0e };
    One { fname = "i1e"; f1 = Nx.i1e };
    One { fname = "sigmoid"; f1 = Nx.sigmoid };
    One { fname = "softplus"; f1 = Nx.softplus };
    One { fname = "lgamma"; f1 = Nx.lgamma };
    One { fname = "digamma"; f1 = Nx.digamma };
    Two { fname = "hypot"; f2 = Nx.hypot };
    Two { fname = "atan2"; f2 = Nx.atan2 };
    Three { fname = "lerp"; f3 = Nx.lerp };
    Three { fname = "betainc"; f3 = Nx.betainc };
    Three { fname = "betaincc"; f3 = Nx.betaincc };
    Three { fname = "log_betainc"; f3 = Nx.log_betainc };
    Three { fname = "log_betaincc"; f3 = Nx.log_betaincc };
    Three { fname = "logit_betainc"; f3 = Nx.logit_betainc };
  ]

(* A float format's precision and greatest exponent. *)
type format = { p : int; emax : int }

let f64_format = { p = 53; emax = 1023 }
let f32_format = { p = 24; emax = 127 }
let f16_format = { p = 11; emax = 15 }
let bf16_format = { p = 8; emax = 127 }

(* Zeros, the branch boundaries of the composed forms and their neighbours in
   the format, its smallest subnormal and normal, its largest finite value,
   the infinities and NaN; a coarser grid for three operands. *)
let boundaries f =
  let eps = Float.ldexp 1. (1 - f.p) in
  let near b = [ b; b *. (1. -. (eps /. 2.)); b *. (1. +. eps) ] in
  let pos =
    [
      0.; Float.ldexp 1. (2 - f.emax - f.p); Float.ldexp 1. (1 - f.emax);
      1e-8; 0.25; 1.5; 3.; 10.; 30.; Float.ldexp (2. -. eps) f.emax;
      Float.ldexp 1. (f.emax / 2); Float.infinity;
    ]
    @ List.concat_map near [ 0x1p-28; 0.5; 1.; 2.; 0x1p28 ]
  in
  (Float.nan :: pos) @ List.map Float.neg pos

let coarse =
  [
    0.; -0.; 0x1p-28; 0.5; 1.; 2.; 30.; 0x1p28; Float.infinity; -1.;
    Float.neg_infinity; Float.nan;
  ]

(* Every [k]-tuple of [vs], as [k] rows. *)
let grid k vs =
  let rec tuples k =
    if k = 0 then [ [] ]
    else
      List.concat_map (fun t -> List.map (fun v -> v :: t) vs) (tuples (k - 1))
  in
  let ts = Array.of_list (tuples k) in
  let n = Array.length ts in
  Nx.create f64 [| k; n |]
    (Array.init (k * n) (fun i -> List.nth ts.(i mod n) (i / n)))

let finite_law (type s) ((w : (float, s) D.t), fmt) c =
  let k = arity c in
  let x = grid k (if k = 3 then coarse else boundaries fmt) in
  let n = (Nx.shape x).(1) in
  let xs = Nx.to_array x in
  let operand q i = xs.((q * n) + i) in
  let f x =
    let x = Nx.cast w x in
    Nx.cast f64 (apply c (List.init k (fun r -> Nx.get [ r ] x)))
  in
  let g = Nx.to_array (Rune.grad' (fun x -> Nx.sum (f x)) x) in
  let bad = ref [] in
  for r = 0 to k - 1 do
    let along = Array.init (k * n) (fun i -> if i / n = r then 1. else 0.) in
    let t = Nx.to_array (snd (Rune.jvp' f x (Nx.create f64 [| k; n |] along))) in
    for i = 0 to n - 1 do
      let ops = List.init k (fun q -> operand q i) in
      let gi = g.((r * n) + i) in
      let nan = List.exists Float.is_nan ops in
      if (not nan) && Float.is_finite t.(i) && not (Float.is_finite gi) then
        let ops = String.concat ", " (List.map (Printf.sprintf "%h") ops) in
        bad :=
          Printf.sprintf "operand %d at (%s): tangent %h, gradient %h" r ops
            t.(i) gi
          :: !bad
    done
  done;
  equal ~msg:"gradients not finite where the tangent is" (list string) []
    (List.rev !bad)

(* [pinv] drops a singular value or eigenvalue below its cutoff; the gradient
   at a matrix with one must stay finite wherever forward mode's tangent
   along an element is. *)
let pinv_law hermitian () =
  let a = Nx.create f64 [| 2; 2 |] [| 1.; 0.; 0.; 0. |] in
  let f a = Nx.pinv ~hermitian a in
  let g = Nx.to_array (Rune.grad' (fun a -> Nx.sum (f a)) a) in
  let bad = ref [] in
  for i = 0 to 3 do
    let e = Array.init 4 (fun j -> if i = j then 1. else 0.) in
    let t = Nx.to_array (snd (Rune.jvp' f a (Nx.create f64 [| 2; 2 |] e))) in
    let tangent = Array.fold_left ( +. ) 0. t in
    if Float.is_finite tangent && not (Float.is_finite g.(i)) then
      bad :=
        Printf.sprintf "element %d: tangent %h, gradient %h" i tangent g.(i)
        :: !bad
  done;
  equal ~msg:"gradients not finite where the tangent is" (list string) []
    (List.rev !bad);
  (* Of pinv at fixed rank, [d sum (pinv a) = -da00 + da01 + da10] here; under
     [~hermitian] [a] is its lower triangle, so [da01] is [da10]. *)
  let want = if hermitian then [| -1.; 0.; 2.; 0. |] else [| -1.; 1.; 1.; 0. |] in
  equal ~msg:"the fixed-rank gradient" (array (float 1e-12)) want g

let finite_cases =
  [
    test "pinv of a singular matrix" (pinv_law false);
    test "pinv of a singular Hermitian matrix" (pinv_law true);
    cases "float64" ~id:fname composed (finite_law (f64, f64_format));
    cases "float32" ~id:fname composed (finite_law (Nx.float32, f32_format));
    cases "float16" ~id:fname composed (finite_law (Nx.float16, f16_format));
    cases "bfloat16" ~id:fname composed (finite_law (Nx.bfloat16, bf16_format));
  ]

(* Values the conventions state *)

let floats = array (float 1e-12)
let signed = array (pair bool float_exact)
let with_signs a = Array.map (fun x -> (Float.sign_bit x, x)) (Nx.to_array a)
let z re im = Nx.create c128 [| 1 |] [| { Complex.re; im } |]
let pairs a = Array.map (fun (c : Complex.t) -> (c.re, c.im)) (Nx.to_array a)
let close_pairs = array (pair (float 1e-12) (float 1e-12))
let both (a, b) = Array.append (Nx.to_array a) (Nx.to_array b)
let two () = T.(pair tensor tensor)

(* The logarithms' gradient is [1 / (x ln b)] at every non-zero [x], below
   zero too, where the value is NaN: Nx.log's convention, which Nx.log10
   keeps by scaling log2's on both arms of its guard. Eager and compiled. *)
let test_logarithms () =
  Compiled.here ();
  let x = v [| -1.; -10.; -0.5; 2.; 1e300 |] in
  let at name f ln_b =
    let want = Array.map (fun x -> 1. /. (x *. ln_b)) (Nx.to_array x) in
    let grad x = Rune.grad' (fun x -> Nx.sum (f x)) x in
    equal ~msg:name floats want (Nx.to_array (grad x));
    equal ~msg:(name ^ " compiled") floats want (Nx.to_array (Rune.jit' grad x))
  in
  at "log" Nx.log 1.;
  at "log2" Nx.log2 (Float.log 2.);
  at "log10" Nx.log10 (Float.log 10.)

(* sinc's derivatives

   Below [|x| = ½] sinc is its Taylor series in [x²], whose coefficients
   [sinc_series] gives, and its derivatives at and near [0] are the series': at
   [0] the odd ones are [0], the second is [-π²/3] and the fourth [π⁴/5].
   Elsewhere the first is [(cos (πx) - sinc x) / x], which is [(-1)ⁿ / n] at an
   integer [n]. *)

(* The coefficient of [x²ᵏ], [(-1)ᵏ π²ᵏ / (2k + 1)!]. *)
let sinc_series k =
  let c = ref 1. in
  for j = 1 to k do
    c := -. !c *. Float.pi *. Float.pi /. Float.of_int (2 * j * ((2 * j) + 1))
  done;
  !c

(* The first derivative: the series' to [x²⁴] below [½], where the next term is
   under 2⁻⁷⁰, and the closed form above. *)
let sinc_d1 x =
  if Float.abs x < 0.5 then begin
    let d = ref 0. in
    for k = 12 downto 1 do
      d := (!d *. x *. x) +. (Float.of_int (2 * k) *. sinc_series k)
    done;
    !d *. x
  end
  else
    let p = Float.pi *. x in
    (Float.cos p -. (Float.sin p /. p)) /. x

let sinc_gen =
  let open Gen in
  with_pp
    (fun ppf x -> Format.fprintf ppf "%.17g" x)
    (frequency
       [
         (3, float_range (-8.) 8.);
         (1, float_range (-1.) 1.);
         (1, constant 0.);
         (1, map (fun e -> Float.ldexp 1. (-e)) (int_range 1 60));
         (1, map (fun e -> -.Float.ldexp 1. (-e)) (int_range 1 60));
         (1, map Float.of_int (int_range (-6) 6));
         ( 1,
           let+ n = int_range (-6) 6 and+ e = int_range 4 30 in
           Float.of_int n +. Float.ldexp 1. (-e) );
       ])

(* At float32 the derivative is within [2⁻²¹] of the exact one, 8 units of
   [2⁻²⁴]: over every float32 in [[2⁻⁸, 8)] the largest error is 6.7 units, at
   0.69 on the quotient's side of ½, where sin's and cos's 2 ulps and the
   roundings bound it at 18 to first order. The quotient below ½ would err by up
   to 14.8 units near ¼, and by [6.5e-4] near [0]. At float64 within [2⁻⁴⁹],
   twice the largest difference from [sinc_d1] measured, 8 units of [2⁻⁵³]: the
   derivative errs by up to 6 and [sinc_d1] by up to 4.5. The examples are a
   draw the quotient failed, at 0.31, and the points of the largest errors
   measured. *)
let sinc_examples =
  [ 0.31237856069554404; 0x1.01bd74p-2; 0x1.6012cp-1; 0x1.465108p-1 ]

let sinc_law x =
  cover "at 0" (x = 0.);
  cover "below 1/2, not 0" (x <> 0. && Float.abs x < 0.5);
  cover "at an integer but 0" (x <> 0. && Float.is_integer x);
  let at (type s) (dt : (float, s) Nx.dtype) tol =
    let x = Nx.Dtype.of_float dt x in
    let g =
      Rune.grad' (fun x -> Nx.sum (Nx.sinc x)) (Nx.create dt [| 1 |] [| x |])
    in
    let want = sinc_d1 x in
    equal ~msg:(Nx.Dtype.name dt) (float tol) want
      (Nx.item [ 0 ] (Nx.cast f64 g))
  in
  at f64 0x1p-49;
  at Nx.float32 0x1p-21

let test_sinc_at_zero () =
  let derivative f x = Rune.grad' (fun x -> Nx.sum (f x)) x in
  let check (type s) (dt : (float, s) Nx.dtype) rel =
    let d1 = derivative Nx.sinc in
    let d2 = derivative d1 in
    let d3 = derivative d2 in
    let d4 = derivative d3 in
    let at d =
      Nx.item [ 0 ] (Nx.cast f64 (d (Nx.create dt [| 1 |] [| 0. |])))
    in
    let name = Nx.Dtype.name dt in
    equal ~msg:(name ^ " first") float_exact 0. (Float.abs (at d1));
    equal ~msg:(name ^ " second") (float_rel ~rel ~abs:0.)
      (2. *. sinc_series 1)
      (at d2);
    equal ~msg:(name ^ " third") float_exact 0. (Float.abs (at d3));
    equal ~msg:(name ^ " fourth") (float_rel ~rel ~abs:0.)
      (24. *. sinc_series 2)
      (at d4)
  in
  check f64 1e-15;
  check Nx.float32 1e-6

(* hypot's gradient

   [(x / r, y / r)] in both modes wherever [r] is positive and finite: at
   subnormal, tiny, unit and huge magnitudes, at ties and beside them, and
   beside a zero or a far smaller operand; for [Nx.magnitude], [x / r - i y /
   r]. The reference divides operands scaled by a power of two into the normal
   range, where [Float.hypot] and the quotients keep float64's precision. *)

let hypot_gen =
  let open Gen in
  let exponents =
    [ -1074; -1060; -1040; -1023; -1000; -600; 0; 600; 1000; 1022 ]
  and ratios = [ 0.; 0x1p-60; 1. /. 3.; 1. -. epsilon_float; 1. ] in
  (let+ e = of_list exponents
   and+ m = float_range 1. 1.5
   and+ k = of_list ratios
   and+ swap = bool
   and+ neg_a = bool
   and+ neg_b = bool in
   let a = Float.ldexp m e in
   let b = a *. k in
   let a = if neg_a then -.a else a and b = if neg_b then -.b else b in
   if swap then (b, a) else (a, b))
  |> with_pp (fun ppf (a, b) -> Format.fprintf ppf "x %h, y %h" a b)

let unit_of a b =
  let s = Float.max (Float.abs a) (Float.abs b) in
  let c =
    if s < 0x1p-900 then 0x1p600 else if s > 0x1p900 then 0x1p-600 else 1.
  in
  let a = a *. c and b = b *. c in
  let r = Float.hypot a b in
  (a /. r, b /. r)

let hypot_law (a, b) =
  let sub x = x <> 0. && Float.abs x < 0x1p-1022 in
  cover "a subnormal operand" (sub a || sub b);
  cover "a tie" (Float.abs a = Float.abs b);
  cover "a zero" (a = 0. || b = 0.);
  cover "a magnitude past 2^512"
    (Float.max (Float.abs a) (Float.abs b) > 0x1p512);
  let ux, uy = unit_of a b in
  let near = pair (float 1e-14) (float 1e-14) in
  let x = v [| a |] and y = v [| b |] in
  let item t = Nx.item [ 0 ] t in
  let gx, gy =
    Rune.grad (two ()) (fun (x, y) -> Nx.sum (Nx.hypot x y)) (x, y)
  in
  equal ~msg:"grad" near (ux, uy) (item gx, item gy);
  let along t =
    item
      (snd (Rune.jvp (two ()) T.tensor (fun (x, y) -> Nx.hypot x y) (x, y) t))
  in
  let zero = v [| 0. |] and one = v [| 1. |] in
  equal ~msg:"jvp" near (ux, uy) (along (one, zero), along (zero, one));
  let g = Rune.grad' (fun z -> Nx.sum (Nx.magnitude f64 z)) (z a b) in
  let c : Complex.t = Nx.item [ 0 ] g in
  equal ~msg:"magnitude's grad" near (ux, -.uy) (c.re, c.im)

(* Softmax and log-softmax shift each lane by its greatest element, on which
   their values do not depend: their gradients agree with finite differences,
   where that element ties with another too. *)
(* Lane [l] of a matrix of shape [s] along [axis]: its elements' positions. *)
let lane s axis l =
  List.init s.(axis) (fun k ->
      if axis = 0 then (k * s.(1)) + l else (l * s.(1)) + k)

(* The position in lane [l] of its greatest [scale x], the first one. *)
let greatest s axis scale xs l =
  List.fold_left
    (fun g i -> if scale *. xs.(i) > scale *. xs.(g) then i else g)
    (List.hd (lane s axis l))
    (lane s axis l)

(* In half the cases, each lane's greatest element is copied to another of
   its positions, so that it ties there. *)
let normalised_gen =
  let open Gen in
  let pp ppf (log, axis, scale, s, _) =
    Format.fprintf ppf "%s along %d, scale %g, [%d; %d]"
      (if log then "log_softmax" else "softmax")
      axis scale s.(0) s.(1)
  in
  with_pp pp
    (let* tie = bool in
     let* axis = int_range 0 1 in
     let low a = if tie && a = axis then 2 else 1 in
     let* m = int_range (low 0) 3 in
     let* n = int_range (low 1) 4 in
     let s = [| m; n |] in
     let+ log = bool
     and+ scale = of_list [ 1.; 0.25; -2.; 3. ]
     and+ xs =
       array ~size:(constant (m * n))
         (frequency [ (1, of_list [ -1.; 0.5; 2. ]); (2, float_range (-3.) 3.) ])
     in
     let xs = Array.copy xs in
     if tie then
       for l = 0 to s.(1 - axis) - 1 do
         let g = greatest s axis scale xs l in
         let other = List.find (fun i -> i <> g) (lane s axis l) in
         xs.(other) <- xs.(g)
       done;
     (log, axis, scale, s, xs))

let normalised_law (log, axis, scale, s, xs) =
  let f = if log then Nx.log_softmax else Nx.softmax in
  let x = Nx.create f64 s xs in
  let tied l =
    let g = greatest s axis scale xs l in
    List.exists
      (fun i -> i <> g && scale *. xs.(i) = scale *. xs.(g))
      (lane s axis l)
  in
  cover "a lane whose greatest element ties"
    (List.exists tied (List.init s.(1 - axis) Fun.id));
  cover "log_softmax" log;
  let w = Nx.create f64 s (spread 0.7 (numel s)) in
  let loss x = Nx.sum (Nx.mul w (f ~axes:[ axis ] ~scale x)) in
  equal ~msg:"finite differences" (result unit string) (Ok ())
    (Rune.check_grads T.tensor loss x)

(* Under [~where], their gradients agree with finite differences, and are
   exactly zero at each element outside it, a lane holding none
   included. *)
let where_gen =
  let open Gen in
  let pp ppf (log, axis, _, s, _, _) =
    Format.fprintf ppf "%s along %d, [%d; %d]"
      (if log then "log_softmax" else "softmax")
      axis s.(0) s.(1)
  in
  with_pp pp
    (let* m = int_range 1 3 in
     let* n = int_range 1 4 in
     let+ log = bool
     and+ axis = int_range 0 1
     and+ scale = of_list [ 1.; -2. ]
     and+ held = array ~size:(constant (m * n)) (frequency [ (2, constant true); (1, constant false) ])
     and+ xs = array ~size:(constant (m * n)) (float_range (-3.) 3.) in
     (log, axis, scale, [| m; n |], held, xs))

type normaliser = {
  f :
    'r 'd.
    ?axes:int list ->
    ?scale:float ->
    ?where:'d Nx.bool_t ->
    (float, 'r, 'd) Nx.t ->
    (float, 'r, 'd) Nx.t;
}

let normaliser log =
  if log then { f = Nx.log_softmax } else { f = Nx.softmax }

let where_loss n ~axis ~scale where w x =
  Nx.sum
    (Nx.where where
       (Nx.mul w (n.f ~axes:[ axis ] ~scale ~where x))
       (Nx.zeros_like x))

let where_law (log, axis, scale, s, held, xs) =
  let f = normaliser log in
  let x = Nx.create f64 s xs and where = Nx.create Nx.bool s held in
  let none l = List.for_all (fun i -> not held.(i)) (lane s axis l) in
  cover "a lane holding none" (List.exists none (List.init s.(1 - axis) Fun.id));
  cover "an element outside where" (Array.exists not held);
  (* log_softmax is -inf outside where: the loss reads only the held. *)
  let w =
    Nx.create f64 s
      (Array.mapi (fun i v -> if held.(i) then v else 0.) (spread 0.7 (numel s)))
  in
  let loss = where_loss f ~axis ~scale where w in
  equal ~msg:"finite differences" (result unit string) (Ok ())
    (Rune.check_grads T.tensor loss x);
  let g = Nx.to_array (Rune.grad' loss x) in
  Array.iteri
    (fun i h ->
      if not h then
        equal ~msg:"outside where" float_exact 0. (Float.abs g.(i)))
    held

(* At float32, whose masked operand is stored as at float64, and at the
   narrow floats, whose path reads the mask in each pass, the gradient is
   float64's of the rounded operands within [16 u] of the largest of its
   elements plus one, [u] the dtype's unit roundoff: the forward pass rounds
   once, the backward pass a few times more, and [p (w - Σ p w)] cancels
   terms of [w]'s size. It is exactly zero outside the mask. *)
let where_narrow_law (type r) (dt : (float, r) D.t) u
    (log, axis, scale, s, held, xs) =
  let f = normaliser log in
  let where = Nx.create Nx.bool s held in
  let x = Nx.cast dt (Nx.create f64 s xs) in
  let w =
    Nx.cast dt
      (Nx.create f64 s
         (Array.mapi (fun i v -> if held.(i) then v else 0.) (spread 0.7 (numel s))))
  in
  let g = Nx.to_array (Nx.cast f64 (Rune.grad' (where_loss f ~axis ~scale where w) x)) in
  let wide =
    Nx.to_array
      (Rune.grad' (where_loss f ~axis ~scale where (Nx.cast f64 w)) (Nx.cast f64 x))
  in
  let top = Array.fold_left (fun m v -> Float.max m (Float.abs v)) 0. wide in
  let tol = 16. *. u *. (top +. 1.) in
  Array.iteri
    (fun i h ->
      if not h then equal ~msg:"outside where" float_exact 0. (Float.abs g.(i))
      else if Float.abs (g.(i) -. wide.(i)) > tol then
        failf "%s at %d: %h, float64's %h" (D.name dt) i g.(i) wide.(i))
    held

(* Compiled, their gradients are the eager ones. *)
let test_normalised_jit () =
  Compiled.here ();
  let x = Nx.create f64 [| 3; 4 |] (spread 0.2 12) in
  let w = Nx.create f64 [| 3; 4 |] (spread 0.7 12) in
  let where =
    Nx.create Nx.bool [| 3; 4 |] (Array.init 12 (fun i -> i mod 3 <> 0 && i < 8))
  in
  List.iter
    (fun (name, loss) ->
      equal ~msg:name (array (float 1e-12))
        (Nx.to_array (Rune.grad' loss x))
        (Nx.to_array (Rune.grad' (Rune.jit' loss) x)))
    [
      ("softmax", fun x -> Nx.sum (Nx.mul w (Nx.softmax ~axes:[ 1 ] ~scale:0.7 x)));
      ( "log_softmax",
        fun x -> Nx.sum (Nx.mul w (Nx.log_softmax ~axes:[ 0 ] ~scale:(-1.5) x)) );
      ( "softmax under where",
        where_loss (normaliser false) ~axis:1 ~scale:1. where w );
      ( "log_softmax under where",
        where_loss (normaliser true) ~axis:0 ~scale:(-1.5) where w );
    ]

(* Mapped over a batch with a mask the map does not batch, their gradients
   are each example's. *)
let test_normalised_vmap () =
  let xs = Nx.create f64 [| 3; 3; 4 |] (spread 0.4 36) in
  let w = Nx.create f64 [| 3; 4 |] (spread 0.7 12) in
  let where =
    Nx.create Nx.bool [| 3; 4 |] (Array.init 12 (fun i -> i mod 3 <> 0 && i < 8))
  in
  List.iter
    (fun (name, f, axis) ->
      let grad x = Rune.grad' (where_loss f ~axis ~scale:0.5 where w) x in
      let each =
        Nx.stack (List.init 3 (fun b -> grad (Nx.slice [ I b ] xs)))
      in
      equal ~msg:name (array (float 1e-12)) (Nx.to_array each)
        (Nx.to_array (Rune.vmap' grad xs)))
    [ ("softmax", normaliser false, 1); ("log_softmax", normaliser true, 0) ]

(* The gradient of a real [f] of [z = x + iy] is [∂f/∂x - i ∂f/∂y], and a
   pullback applies [f'(z)] to its cotangent. *)
let test_complex () =
  let z0 = z 1. 2. in
  let g f = pairs (Rune.grad' f z0) in
  let re x = Nx.sum (Nx.real f64 x) in
  equal ~msg:"|z|²" close_pairs
    [| (2., -4.) |]
    (g (fun z -> re (Nx.mul z (Nx.conjugate z))));
  let c = Nx.complex c128 ~re:(v [| 3. |]) ~im:(v [| 4. |]) in
  equal ~msg:"Re (c z)" close_pairs
    [| (3., 4.) |]
    (g (fun z -> re (Nx.mul z c)));
  equal ~msg:"Im z" close_pairs
    [| (0., -1.) |]
    (g (fun z -> Nx.sum (Nx.imag f64 z)));
  let y, pullback = Rune.vjp' Nx.exp z0 in
  let w = z 0.5 (-1.) in
  equal ~msg:"exp's pullback" close_pairs
    (pairs (Nx.mul y w))
    (pairs (pullback w))

(* A factorisation's values alone have finite gradients where values repeat,
   where its vectors' tangents are not finite: the sum of [eigvalsh]'s is the
   trace, whose gradient is the identity, and the sum of the squares of
   [svdvals]'s is [‖a‖_F²], whose gradient is [2 a]. *)
let test_repeated_values () =
  let i = Nx.eye f64 3 in
  equal ~msg:"eigvalsh at the identity" floats (Nx.to_array i)
    (Nx.to_array (Rune.grad' (fun a -> Nx.sum (Nx.eigvalsh f64 a)) i));
  let a = Nx.create f64 [| 3; 2 |] [| 2.; 0.; 0.; 2.; 0.; 0. |] in
  equal ~msg:"svdvals of two equal values" floats
    (Nx.to_array (Nx.mul_s a 2.))
    (Nx.to_array
       (Rune.grad' (fun a -> Nx.sum (Nx.square (Nx.svdvals f64 a))) a))

(* Softplus is smooth, of derivative the logistic function: at both zeros,
   subnormals, the infinities and magnitudes where either arm of its form
   saturates, each an example. The reference is [Nx.sigmoid], within 3 ulps
   of the logistic function, 7u relative. The gradient is within 9u: below
   0, [Nx.exp]'s 5u and three roundings; from 0, those through [1 - q] with
   [q <= 1/2], and the subtraction's rounding. So the two lie within 16u, 8
   epsilon_float, of each other, to first order. *)
let softplus_specials =
  [
    0.; -0.; 0x1p-1074; -0x1p-1074; 0x1p-1022; -0x1p-1022; Float.infinity;
    Float.neg_infinity; 1e300; -1e300; 750.; -750.; 37.; -37.;
  ]

let softplus_points =
  Gen.(
    with_pp
      (fun ppf x -> Format.fprintf ppf "%h" x)
      (frequency
         [ (4, float_range (-50.) 50.); (1, of_list softplus_specials) ]))

let softplus_law x =
  let at = v [| x |] in
  equal
    (array (float_rel ~rel:(8. *. epsilon_float) ~abs:0x1p-1074))
    (Nx.to_array (Nx.sigmoid at))
    (Nx.to_array (Rune.grad' (fun x -> Nx.sum (Nx.softplus x)) at))

let test_kinks () =
  equal ~msg:"abs at both zeros" floats [| 1.; 1.; -1. |]
    (Nx.to_array
       (Rune.grad' (fun x -> Nx.sum (Nx.abs x)) (v [| 0.; -0.; -2. |])));
  let maximum (a, b) = Nx.sum (Nx.maximum a b) in
  equal ~msg:"maximum's ties" floats [| 0.5; 1.; 0.5; 0. |]
    (both (Rune.grad (two ()) maximum (v [| 1.; 2. |], v [| 1.; 0. |])));
  equal ~msg:"maximum beside a NaN" floats [| 0.; 0.; 0.; 0. |]
    (both
       (Rune.grad (two ()) maximum
          (v [| Float.nan; 1. |], v [| 1.; Float.nan |])));
  let softplus' dt =
    Nx.to_array
      (Nx.cast Nx.float64
         (Rune.grad'
            (fun x -> Nx.sum (Nx.softplus x))
            (Nx.cast dt (v [| 0.; -0. |]))))
  in
  equal ~msg:"softplus at both zeros" (array float_exact) [| 0.5; 0.5 |]
    (softplus' Nx.float64);
  equal ~msg:"softplus at both zeros, float32" (array float_exact)
    [| 0.5; 0.5 |] (softplus' Nx.float32);
  equal ~msg:"an infinite logsumexp" floats [| 0.5; 0.5; 0. |]
    (Nx.to_array
       (Rune.grad'
          (fun x -> Nx.sum (Nx.logsumexp x))
          (v [| Float.infinity; Float.infinity; 1. |])));
  let r = Float.sqrt 0.5 in
  equal ~msg:"hypot where its operands' magnitudes tie" floats
    [| r; -.r; r; r |]
    (both
       (Rune.grad (two ())
          (fun (a, b) -> Nx.sum (Nx.hypot a b))
          (v [| 1.; -2. |], v [| 1.; 2. |])));
  equal ~msg:"pow along a zero exponent and a zero base" floats
    [| 0.; 0.; 0.; 0.; 0.; Float.log 2. |]
    (both
       (Rune.grad (two ())
          (fun (a, b) -> Nx.sum (Nx.pow a b))
          (v [| 0.; 0.; 2. |], v [| 2.; 0.; 0. |])));
  (* More ties than a narrow float counts: 65536 float16 ones each take 2^-16,
     and 257 bfloat16 ones 1/257 rounded, 255 2^-16. *)
  let ends dt n =
    let g = Rune.grad' Nx.max (Nx.ones dt [| n |]) in
    Nx.to_array (Nx.cast Nx.float64 (Nx.stack [ Nx.min g; Nx.max g ]))
  in
  equal ~msg:"max's 65536 ties, float16" floats [| 0x1p-16; 0x1p-16 |]
    (ends Nx.float16 65536);
  equal ~msg:"max's 257 ties, bfloat16" floats
    [| 255. *. 0x1p-16; 255. *. 0x1p-16 |]
    (ends Nx.bfloat16 257);
  (* A mean of moments divides its cotangent by more terms than a narrow float
     counts, as the running mean at the last of as many, under reverse mode and
     as a linear function's transpose: 65536 float16 terms each take 2^-16, and
     257 bfloat16 ones 1/257 rounded, 255 2^-16. *)
  let moments ?(all = false) ~scan ~transpose dt n =
    let any = D.Any dt in
    let prog = P.of_node ~ins:[| any |] (Op1 (Copy, any, 0)) in
    let layout = L.contiguous (Iarray.of_list [ 1; n ]) in
    let mean x =
      let x = Nx.reshape [| 1; n |] x in
      if scan then
        fst
          (Nx.Prim.eval ~by:"test"
             (Scan
                {
                  layout;
                  axis = 1;
                  prog;
                  reduction = Moments (0, dt);
                  loads = [| Plain x |];
                  carry = None;
                  at = None;
                }))
      else
        let (m, _), () =
          Nx.Prim.eval ~by:"test"
            (Reduce
               {
                 layout;
                 axes = [| 1 |];
                 prog;
                 reductions = [ Moments (0, dt) ];
                 loads = [| Plain x |];
                 at = None;
               })
        in
        m
    in
    (* The cotangent of the means: each 1 / n where [all], else 1 at the
       last. *)
    let ct m =
      if all then Nx.full_like m (D.of_float dt (1. /. Float.of_int n))
      else if scan then
        let zero = D.of_float dt 0. in
        Nx.pad [| (0, 0); (n - 1, 0) |] zero (Nx.ones dt [| 1; 1 |])
      else Nx.ones_like m
    in
    let x = Nx.ones dt [| n |] in
    let g =
      if transpose then
        Rune.linear_transpose T.tensor T.tensor mean x (ct (mean x))
      else Rune.grad' (fun x -> let m = mean x in Nx.sum (Nx.mul m (ct m))) x
    in
    Nx.to_array (Nx.cast Nx.float64 (Nx.stack [ Nx.min g; Nx.max g ]))
  in
  List.iter
    (fun (scan, transpose) ->
      let what =
        (if scan then "a running mean" else "a mean")
        ^ if transpose then ", transposed" else ""
      in
      equal ~msg:(what ^ " of 65536, float16") floats [| 0x1p-16; 0x1p-16 |]
        (moments ~scan ~transpose Nx.float16 65536);
      equal ~msg:(what ^ " of 257, bfloat16") floats
        [| 255. *. 0x1p-16; 255. *. 0x1p-16 |]
        (moments ~scan ~transpose Nx.bfloat16 257))
    [ (false, false); (true, false); (false, true); (true, true) ];
  (* The mean of 65536 float16 running means: element 0's gradient is 2^-16
     H(65536) rounded once, 0x1.754p-13, the last's 2^-32, which rounds to 0.
     That lies 0.05 float16 ulp below a tie, and the sum may take its terms in
     any order: within one float16 ulp, 2^-23. *)
  List.iter
    (fun transpose ->
      equal ~msg:"the mean of running means, float16"
        (array (float 0x1p-23))
        [| 0.; 0x1.754p-13 |]
        (moments ~all:true ~scan:true ~transpose Nx.float16 65536))
    [ false; true ]

(* The operand [Nx.where] does not select takes [+0.], so an infinite derivative
   there makes the gradient NaN; an operand computed on its domain, or from a
   detached input, does not. *)
let test_selections () =
  let at0 = v [| 0. |] in
  let picked x = Nx.greater_s x (-1.) and positive x = Nx.greater_s x 0. in
  equal ~msg:"the unselected operand's cotangent is +0." signed
    [| (true, -0.) |]
    (with_signs
       (snd
          (Rune.grad (two ())
             (fun (x, y) -> Nx.sum (Nx.where (picked x) x (Nx.neg y)))
             (at0, v [| 3. |]))));
  equal ~msg:"an unselected log at 0." bits_t
    (bits (v [| Float.nan |]))
    (bits (Rune.grad' (fun x -> Nx.sum (Nx.where (picked x) x (Nx.log x))) at0));
  let on_domain other x =
    Nx.sum
      (Nx.where (positive x) (Nx.log (Nx.where (positive x) x (other x))) x)
  in
  equal ~msg:"a log computed on its domain" floats [| 1. |]
    (Nx.to_array (Rune.grad' (on_domain Nx.ones_like) at0));
  equal ~msg:"a log of a detached input" floats [| 1. |]
    (Nx.to_array (Rune.grad' (on_domain Rune.detach) at0))

(* A single contribution keeps a zero's sign through maps, reductions, pads,
   windows and slices; through a gather or a broadcast it is added to [+0.]. An
   element that receives none is [+0.]. Each function's cotangent is [-0.] at
   every element of [op x]. *)
let test_zeros () =
  let g op xs =
    let f x =
      let y = op x in
      Nx.sum (Nx.mul y (Nx.full_like y (-0.)))
    in
    with_signs (Rune.grad' f (v xs))
  in
  equal ~msg:"a square at -0." signed
    [| (true, -0.) |]
    (with_signs (Rune.grad' (fun x -> Nx.sum (Nx.mul x x)) (v [| -0. |])));
  equal ~msg:"a map and a sum" signed [| (true, -0.) |] (g Nx.sin [| 0. |]);
  equal ~msg:"abs of a negative" signed [| (false, 0.) |] (g Nx.abs [| -1. |]);
  equal ~msg:"abs of a negative, from +0." signed
    [| (true, -0.) |]
    (with_signs
       (Rune.grad'
          (fun x -> Nx.sum (Nx.mul (Nx.abs x) (Nx.zeros_like x)))
          (v [| -1. |])));
  equal ~msg:"a pad" signed
    [| (true, -0.) |]
    (g (Nx.pad [| (1, 2) |] 3.) [| 1. |]);
  equal ~msg:"windows" signed
    [| (true, -0.); (true, -0.) |]
    (g
       (fun x ->
         Nx.extract_patches ~stride:[| 2 |] ~kernel_size:[| 2 |]
           (Nx.reshape [| 1; 2 |] x))
       [| 1.; 2. |]);
  equal ~msg:"a slice" signed
    [| (true, -0.); (false, 0.) |]
    (g (Nx.slice [ R (0, 1) ]) [| 1.; 2. |]);
  (* A running sum's carry receives one contribution from each element; of one
     element, that one. *)
  equal ~msg:"a running sum's carry" signed
    [| (true, -0.) |]
    (g
       (fun c ->
         scan1
           ~carry:(Nx.reshape [| 1; 1 |] c)
           (Monoid (Sum, 0, f64))
           (Nx.reshape [| 1; 1 |] (v [| 2. |])))
       [| 1. |]);
  equal ~msg:"a gather" signed
    [| (false, 0.); (false, 0.) |]
    (g (Nx.take (Nx.create Nx.int64 [| 1 |] [| 0L |])) [| 1.; 2. |]);
  equal ~msg:"a broadcast's copies" signed
    [| (false, 0.) |]
    (g (Nx.broadcast_to [| 2 |]) [| 1. |])

(* Two reads of regions of one array, eagerly and compiled: each element
   receives the contributions of the reads that reach it alone, so that one
   [-0.] keeps its sign, and an element no read reaches is [+0.]. Each
   read's cotangent is [-0.] at every element. *)
let test_region_zeros () =
  Compiled.here ();
  let zeroed y = Nx.sum (Nx.mul y (Nx.full_like y (-0.))) in
  let two r s x = Nx.add (zeroed (r x)) (zeroed (s x)) in
  let check msg want f xs =
    let x = v xs in
    equal ~msg signed want (with_signs (Rune.grad' f x));
    let g = Rune.jit T.(tensor @-> returns tensor) (Rune.grad' f) in
    equal ~msg:(msg ^ ", compiled") signed want (with_signs (g x))
  in
  let neg = (true, -0.) and pos = (false, 0.) in
  let windows window step = Nx.sliding_window ~window ~step in
  check "two rows" [| neg; neg |]
    (two (Nx.get [ 0 ]) (Nx.get [ 1 ]))
    [| 1.; 2. |];
  check "a slice by steps and a row" [| neg; neg; neg; pos |]
    (two (Nx.slice [ Rs (0, 3, 2) ]) (Nx.get [ 1 ]))
    [| 1.; 2.; 3.; 4. |];
  check "windows and a row" [| neg; neg; neg; pos |]
    (two (windows 1 2) (Nx.get [ 1 ]))
    [| 1.; 2.; 3.; 4. |];
  check "two reads of windows" [| neg; pos; neg; neg |]
    (two (windows 1 2) (windows 1 3))
    [| 1.; 2.; 3.; 4. |];
  check "windows apart and a row" [| neg; neg; neg; neg; neg |]
    (two (windows 2 3) (Nx.get [ 2 ]))
    [| 1.; 2.; 3.; 4.; 5. |];
  (* The second read's slice holds elements its windows do not reach, which the
     first read does. *)
  check "windows apart, one read through a slice" (Array.make 8 neg)
    (two (windows 2 4) (fun x -> windows 2 4 (Nx.slice [ R (2, 8) ] x)))
    [| 1.; 2.; 3.; 4.; 5.; 6.; 7.; 8. |];
  (* Along the second axis a dilated window spans 3 of 2: no window. *)
  let patches x =
    Nx.extract_patches ~dilation:[| 1; 2 |] ~kernel_size:[| 2; 2 |]
      (Nx.reshape [| 1; 3; 2 |] x)
  in
  check "no window and the whole" (Array.make 6 neg) (two patches Fun.id)
    [| 1.; 2.; 3.; 4.; 5.; 6. |];
  (* The same reads along the columns of an array cut along its rows across two
     devices, where each read keeps the rows whole. *)
  let module Two = Operand.Two in
  let check_cut msg want f =
    let x = Nx.place (Two.split ~axis:0) (Nx.full f64 [| 4; 6 |] 1.) in
    let signs g = with_signs (Nx.place Nx.Host.on g) in
    let want = Array.concat (List.init 4 (fun _ -> want)) in
    equal ~msg:(msg ^ ", cut") signed want (signs (Rune.grad' f x));
    let g = Rune.jit T.(tensor @-> returns tensor) (Rune.grad' f) in
    equal ~msg:(msg ^ ", cut, compiled") signed want (signs (g x))
  in
  let cols a b = Nx.slice [ A; R (a, b) ] in
  check_cut "two parts of columns" (Array.make 6 neg) (fun x ->
      zeroed (Nx.concatenate ~axis:1 [ cols 0 3 x; cols 3 6 x ]));
  check_cut "even and odd columns" (Array.make 6 neg)
    (two (Nx.slice [ A; Rs (0, 6, 2) ]) (Nx.slice [ A; Rs (1, 6, 2) ]));
  (* Columns [2; 3] sum the two reads' [-0.], laid over the held part. *)
  check_cut "two overlapping parts of columns" (Array.make 6 neg)
    (two (cols 0 4) (cols 2 6));
  check_cut "windows apart and a column"
    [| neg; neg; neg; neg; neg; pos |]
    (two (Nx.sliding_window ~axis:1 ~window:2 ~step:3) (cols 2 3));
  let windows x = Nx.sliding_window ~axis:1 ~window:1 ~step:2 x in
  check_cut "windows apart, one read through a slice" (Array.make 6 neg)
    (two windows (fun x -> windows (cols 1 6 x)));
  (* A transpose and a reshape that keep the rows of each read whole. *)
  let cut_moved msg want f = check_cut msg want (two f (cols 4 6)) in
  cut_moved "columns through a transpose" [| neg; neg; pos; pos; neg; neg |]
    (fun x -> Nx.slice [ R (0, 2) ] (Nx.transpose x));
  cut_moved "columns through a reshape" [| neg; neg; neg; pos; neg; neg |]
    (fun x -> Nx.slice [ A; R (0, 1) ] (Nx.reshape [| 4; 2; 3 |] x))

(* Two reads of a [4; 4] array, one through a movement, eagerly and compiled, on
   the host and on two devices: each element keeps the [-0.] of the read that
   reaches it alone. *)
type moved_read = { f : 'd. 'd Nx.float64_t -> 'd Nx.float64_t }

let test_moved_zeros () =
  Compiled.here ();
  let module Two = Operand.Two in
  let zeroed y = Nx.sum (Nx.mul y (Nx.full_like y (-0.))) in
  let x = Nx.create f64 [| 4; 4 |] (Array.init 16 (fun i -> Float.of_int i)) in
  let check msg want { f } { f = g } =
    let want =
      Array.init 16 (fun i ->
          if want.[i] = '-' then (true, -0.) else (false, 0.))
    in
    let at (type d) where (p : d Nx.Placement.t) =
      let x = Nx.place p x in
      let h x = Nx.add (zeroed (f x)) (zeroed (g x)) in
      let signs g = with_signs (Nx.place Nx.Host.on g) in
      let msg = msg ^ ", " ^ where in
      equal ~msg signed want (signs (Rune.grad' h x));
      let c = Rune.jit T.(tensor @-> returns tensor) (Rune.grad' h) in
      equal ~msg:(msg ^ ", compiled") signed want (signs (c x))
    in
    at "on the host" Nx.Host.on;
    at "on two devices" Two.on
  in
  let rows a b = { f = (fun x -> Nx.slice [ R (a, b) ] x) } in
  check "rows of a transpose and a block" "----------++--++"
    { f = (fun x -> Nx.slice [ R (0, 2) ] (Nx.transpose x)) }
    { f = (fun x -> Nx.slice [ R (0, 2); R (2, 4) ] x) };
  check "a run of a flattening and a row" "--------++++++++"
    { f = (fun x -> Nx.slice [ R (0, 4) ] (Nx.reshape [| 16 |] x)) }
    (rows 1 2);
  check "rows of a flip and a row" "------------++++"
    { f = (fun x -> Nx.slice [ R (1, 3) ] (Nx.flip ~axes:[ 0 ] x)) }
    (rows 0 1);
  (* Each copy of a broadcast element reads it from [+0.]; the elements no copy
     is read of receive nothing through it. *)
  check "rows of a broadcast and rows" "++++++++--------"
    {
      f =
        (fun x ->
          Nx.slice [ R (0, 1); R (0, 2) ] (Nx.broadcast_to [| 2; 4; 4 |] x));
    }
    (rows 2 4);
  check "a window of windows apart and a row" "--++--++++++----"
    {
      f =
        (fun x ->
          Nx.slice
            [ R (0, 2); R (0, 1) ]
            (Nx.sliding_window ~axis:1 ~window:2 ~step:2 x));
    }
    (rows 3 4);
  check "a row of a transpose flattened and a row" "-+++-+++-+++----"
    {
      f =
        (fun x ->
          Nx.slice
            [ R (0, 1) ]
            (Nx.reshape [| 4; 4 |] (Nx.reshape [| 16 |] (Nx.transpose x))));
    }
    (rows 3 4);
  (* Runs of a flattening by steps that cross rows, each a region of [x]:
     [x[0:2, 0::2]] and [x[2:4, 1::2]], then [x[3:1:-1, 2::-2]]. *)
  let flat x = Nx.reshape [| 16 |] x in
  check "two runs by steps across rows of a flattening and a row"
    "-+-+-+-++-+-----"
    {
      f =
        (fun x ->
          let y = flat x in
          Nx.concatenate ~axis:0
            [ Nx.slice [ Rs (0, 8, 2) ] y; Nx.slice [ Rs (9, 16, 2) ] y ]);
    }
    (rows 3 4);
  check "a reversed run by steps across rows of a flattening and a row"
    "----++++-+-+-+-+"
    { f = (fun x -> Nx.slice [ Rs (14, 7, -2) ] (flat x)) }
    (rows 0 1);
  check "columns of a transposed reshape across rows and a row"
    "-+-+-+-+++++----"
    {
      f =
        (fun x ->
          Nx.slice
            [ R (0, 1); R (0, 4) ]
            (Nx.transpose (Nx.reshape [| 8; 2 |] x)));
    }
    (rows 3 4);
  (* Windows that share elements: one window's taps are a region of [x]. Read
     with the windows of a row, which read [x[3, 1:3]] twice, the windows go
     whole, and each window no part reads gives [+0.] to its elements. *)
  let shared x = Nx.sliding_window ~axis:1 ~window:2 ~step:1 x in
  check "a window of windows that share elements and a row" "--++--++++++----"
    { f = (fun x -> Nx.slice [ R (0, 2); R (0, 1) ] (shared x)) }
    (rows 3 4);
  check "a window and a row of windows that share elements, and a row"
    "-+++-+++++++----"
    {
      f =
        (fun x ->
          let y = shared x in
          Nx.concatenate ~axis:0
            [
              Nx.flatten (Nx.slice [ R (0, 2); R (0, 1) ] y);
              Nx.flatten (Nx.slice [ R (3, 4) ] y);
            ]);
    }
    (rows 3 4)

(* Two of a broadcast's three copies of row 0, each element weighted apart: the
   row receives both copies' weights, and row 1 keeps the [-0.] of the read of
   all of [x], which alone reaches it. *)
let test_broadcast_part () =
  Compiled.here ();
  let module Two = Operand.Two in
  let x = Nx.create f64 [| 2; 3 |] [| 1.; 2.; 3.; 4.; 5.; 6. |] in
  let want = [| 5.; 7.; 9.; -0.; -0.; -0. |] in
  let want = Array.map (fun w -> (Float.sign_bit w, w)) want in
  let at (type d) where (p : d Nx.Placement.t) =
    let weights =
      Nx.place p (Nx.create f64 [| 2; 1; 3 |] [| 1.; 2.; 3.; 4.; 5.; 6. |])
    in
    let f x =
      let copies = Nx.broadcast_to [| 3; 2; 3 |] x in
      let part = Nx.slice [ R (1, 3); R (0, 1) ] copies in
      Nx.add
        (Nx.sum (Nx.mul part weights))
        (Nx.sum (Nx.mul x (Nx.full_like x (-0.))))
    in
    let x = Nx.place p x in
    let signs g = with_signs (Nx.place Nx.Host.on g) in
    equal ~msg:where signed want (signs (Rune.grad' f x));
    let g = Rune.jit T.(tensor @-> returns tensor) (Rune.grad' f) in
    equal ~msg:(where ^ ", compiled") signed want (signs (g x))
  in
  at "on the host" Nx.Host.on;
  at "on two devices" Two.on

(* Parts of a movement

   [x] read whole beside parts of a movement of it, a reshape, a transpose and
   flips, then slices by any steps, counts 0 and 1 included: on the host, on two
   devices whole, and on two devices cut along [x]'s first axis. A part is a
   region of [x] where it reads each element of one region of [x] once, in any
   order and direction. Where each part is one and no two different parts share
   an element, each element of [x] receives only what reaches it; on the cut [x]
   each part must also run along each axis of its region with one of its own.
   Otherwise each element no part reads receives a [+0.] too. The reference
   reads the parts of an array of [x]'s flat indices. [x] is weighted by [-0.],
   and each part's elements by [-0.] or small integers, so every sum is exact
   and an element's bits, eagerly and compiled, are the reference's. *)

type spot = On_host | Whole | Cut

(* A part is its [(start, count, step)] along each axis of the movement's
   result. *)
type moved_parts = {
  spot : spot;
  shape : int array;
  reshape : int array;
  perm : int list;
  flips : int list;
  parts : (int * int * int) array list;
}

let pp_moved_parts ppf c =
  let ints sep l = String.concat sep (List.map string_of_int l) in
  let dims a = ints "x" (Array.to_list a) in
  let range (start, count, step) =
    Printf.sprintf "%d from %d by %d" count start step
  in
  let part p = String.concat ", " (List.map range (Array.to_list p)) in
  Format.fprintf ppf "%s %s reshaped %s, transposed [%s], flipped [%s]: [%s]"
    (match c.spot with
    | On_host -> "on the host,"
    | Whole -> "on two devices,"
    | Cut -> "cut along axis 0,")
    (dims c.shape) (dims c.reshape) (ints "; " c.perm) (ints "; " c.flips)
    (String.concat "] [" (List.map part c.parts))

let moved_shape c = Array.of_list (List.map (fun a -> c.reshape.(a)) c.perm)

let moved c x =
  let y = Nx.transpose ~axes:c.perm (Nx.reshape c.reshape x) in
  if c.flips = [] then y else Nx.flip ~axes:c.flips y

let part_of c p y =
  let index (start, count, step) d =
    if count = 0 then Nx.R (start, start)
    else
      let last = start + ((count - 1) * step) in
      (* A stop past the axis's start, [-d - 1], counts from the end to [-1]. *)
      let stop =
        if step > 0 then last + 1 else if last = 0 then -d - 1 else last - 1
      in
      Nx.Rs (start, stop, step)
  in
  let sh = Array.to_list (moved_shape c) in
  Nx.slice (List.map2 index (Array.to_list p) sh) y

let rec factors n =
  if n = 1 then []
  else
    let rec least k = if n mod k = 0 then k else least (k + 1) in
    least 2 :: factors (n / least 2)

let moved_parts_gen =
  let open Gen in
  (* [n] elements along axes that group its prime factors, drawn in order. *)
  let grouped n =
    let* fs = permutation (factors n) in
    let+ joins = list ~size:(constant (List.length fs)) bool in
    let rec group = function
      | f :: rest, j :: js -> (
          match group (rest, js) with
          | g :: gs when j -> (f * g) :: gs
          | gs -> f :: gs)
      | _ -> []
    in
    match group (fs, joins) with [] -> [ 1 ] | g -> g
  in
  let range d =
    let any =
      let* start = int_range 0 (d - 1)
      and+ step = of_list [ 1; -1; 2; -2; 3 ] in
      let room =
        if step > 0 then ((d - 1 - start) / step) + 1 else (start / -step) + 1
      in
      let+ count = frequency [ (1, constant 0); (7, int_range 1 room) ] in
      (start, count, step)
    in
    frequency [ (1, constant (0, d, 1)); (3, any) ]
  in
  let ranges sh =
    let cons d l =
      let+ r = range d and+ l = l in
      r :: l
    in
    map Array.of_list (List.fold_right cons (Array.to_list sh) (constant []))
  in
  (* A block along one axis of the result, whole along the others, which then
     join into runs; most leave an element unread. *)
  let along a sh =
    let k = sh.(a) in
    let* count = int_range (Int.min 2 (k - 1)) (k - 1) in
    let+ start = int_range 0 (k - count) in
    Array.mapi (fun b d -> if b = a then (start, count, 1) else (0, d, 1)) sh
  in
  let blocks ~held k sh =
    let axes = List.init (Array.length sh) Fun.id in
    match List.filter (fun a -> a <> held && sh.(a) > 1) axes with
    | [] -> list ~size:(constant k) (ranges sh)
    | free ->
        let* a = of_list free in
        list ~size:(constant k) (along a sh)
  in
  (* Two blocks along one axis most often share elements. *)
  let parts ~held sh =
    let hold p =
      Array.mapi (fun a r -> if a = held then (0, sh.(a), 1) else r) p
    in
    let one = map List.hd (blocks ~held 1 sh) in
    let some =
      list ~size:(int_range 1 3)
        (map hold (frequency [ (2, ranges sh); (1, one) ]))
    in
    frequency [ (2, some); (1, blocks ~held 1 sh); (1, blocks ~held 2 sh) ]
  in
  let shapes =
    of_list
      [
        [| 4; 4 |];
        [| 2; 3; 4 |];
        [| 4; 6 |];
        [| 3; 4 |];
        [| 8 |];
        [| 8; 2 |];
        [| 2; 1; 4 |];
        [| 1; 6; 2 |];
        [| 2; 2; 2; 2 |];
      ]
  in
  let free =
    let* spot = of_list [ On_host; Whole ] and+ shape = shapes in
    let* g = grouped (Array.fold_left ( * ) 1 shape)
    and+ one = frequency [ (5, constant false); (1, constant true) ] in
    let reshape = Array.of_list (if one then 1 :: g else g) in
    let axes = List.init (Array.length reshape) Fun.id in
    let* perm = frequency [ (2, constant axes); (1, permutation axes) ]
    and+ flips = frequency [ (2, constant []); (1, subsequence axes) ] in
    let c = { spot; shape; reshape; perm; flips; parts = [] } in
    let+ parts = parts ~held:(-1) (moved_shape c) in
    { c with parts }
  in
  (* Rows of a reshape of [x], flipped or not, each two or more of [x]'s rows
     long, along the reshape's other axes, which join within each row. *)
  let runs =
    let* spot = of_list [ On_host; Whole ]
    and+ shape =
      of_list
        [
          [| 4; 6 |];
          [| 2; 3; 4 |];
          [| 6; 4 |];
          [| 8; 3 |];
          [| 2; 2; 6 |];
          [| 9; 2 |];
        ]
    in
    let n = Array.fold_left ( * ) 1 shape in
    let row = shape.(Array.length shape - 1) in
    let fits l = l mod row = 0 && l > row && n mod l = 0 && l < n in
    let* l = of_list (List.filter fits (List.init n (fun i -> i + 1))) in
    let* inner = grouped l
    and+ flips = frequency [ (1, constant []); (3, constant [ 0 ]) ] in
    let reshape = Array.of_list ((n / l) :: inner) in
    let perm = List.init (Array.length reshape) Fun.id in
    let+ rows = along 0 reshape in
    { spot; shape; reshape; perm; flips; parts = [ rows ] }
  in
  (* The cut axis stays, read whole and in order: nx moves a cut through no
     other movement of it. *)
  let cut =
    let* shape =
      of_list
        [
          [| 4; 6 |];
          [| 4; 2; 3 |];
          [| 4; 12 |];
          [| 4; 2; 2; 2 |];
          [| 4; 3; 4 |];
        ]
    in
    let* g = grouped (Array.fold_left ( * ) 1 shape / 4) in
    let reshape = Array.of_list (4 :: g) in
    let axes = List.init (Array.length reshape) Fun.id in
    let* perm = frequency [ (1, constant axes); (1, permutation axes) ] in
    let held = Option.get (List.find_index (( = ) 0) perm) in
    let* flips =
      frequency
        [ (1, constant []); (1, subsequence (List.filter (( <> ) held) axes)) ]
    in
    let c = { spot = Cut; shape; reshape; perm; flips; parts = [] } in
    let+ parts = parts ~held (moved_shape c) in
    { c with parts }
  in
  (* Rows of the axis after the cut one, of two or more whole along the others,
     which join them: [x]'s other elements reshaped along two axes or more. *)
  let cut_runs =
    let* shape = of_list [ [| 4; 12 |]; [| 4; 6 |]; [| 4; 2; 6 |] ] in
    let m = Array.fold_left ( * ) 1 shape / 4 in
    let* a =
      of_list (List.filter (fun a -> m mod a = 0) (List.init (m - 2) (( + ) 2)))
    in
    let* outer = grouped a and+ inner = grouped (m / a) in
    let reshape = Array.of_list ((4 :: outer) @ inner) in
    let perm = List.init (Array.length reshape) Fun.id in
    let+ rows = along 1 reshape in
    { spot = Cut; shape; reshape; perm; flips = []; parts = [ rows ] }
  in
  with_pp pp_moved_parts
    (frequency [ (3, free); (4, runs); (2, cut); (2, cut_runs) ])

let strides s =
  let st = Array.make (Array.length s) 1 in
  for k = Array.length s - 2 downto 0 do
    st.(k) <- st.(k + 1) * s.(k + 1)
  done;
  st

(* Whether the flat indices [ix] of an array of shape [s] are the elements of
   one region of it, each once: distinct, along each axis at positions evenly
   apart, and as many as the product of their numbers of positions. *)
let is_region s ix =
  let st = strides s in
  let even = function
    | a :: b :: _ as l ->
        let rec apart = function
          | x :: (y :: _ as rest) -> y - x = b - a && apart rest
          | _ -> true
        in
        apart l
    | _ -> true
  in
  let along k =
    List.sort_uniq compare
      (Array.to_list (Array.map (fun i -> i / st.(k) mod s.(k)) ix))
  in
  let positions = List.init (Array.length s) along in
  List.length (List.sort_uniq compare (Array.to_list ix)) = Array.length ix
  && List.for_all even positions
  && List.fold_left (fun n l -> n * List.length l) 1 positions = Array.length ix

(* The steps of a part of shape [sh] and flat indices [ix] along its axis [a],
   from its first element: the indices one row along [a] reads, and the flat
   step. *)
let row sh ix a =
  let st = strides sh in
  (Array.init sh.(a) (fun j -> ix.(j * st.(a))), ix.(st.(a)) - ix.(0))

(* Whether each axis of more than one element of a part steps along one axis of
   [x], each along its own: the part is its region's axes in some order. *)
let permutes s sh ix =
  let st = strides s and pst = strides sh in
  let coord i k = i / st.(k) mod s.(k) in
  let changed i j =
    List.filter
      (fun k -> coord i k <> coord j k)
      (List.init (Array.length s) Fun.id)
  in
  let axis a =
    let steps = ref [] in
    Array.iteri
      (fun o i ->
        if o / pst.(a) mod sh.(a) < sh.(a) - 1 then
          steps := changed i ix.(o + pst.(a)) :: !steps)
      ix;
    match List.sort_uniq compare !steps with [ [ k ] ] -> Some k | _ -> None
  in
  let moving =
    List.filter (fun a -> sh.(a) > 1) (List.init (Array.length sh) Fun.id)
  in
  let ks = List.map axis moving in
  List.for_all Option.is_some ks
  && List.length (List.sort_uniq compare ks) = List.length ks

let moved_parts_law c =
  let s = c.shape in
  let n = Array.fold_left ( * ) 1 s in
  let iota = Nx.create f64 s (Array.init n Float.of_int) in
  let y = moved c iota in
  let index p =
    let v = part_of c p y in
    (Nx.shape v, Array.map Float.to_int (Nx.to_array v))
  in
  let reads = List.map index c.parts in
  let read = List.filter (fun (_, ix) -> Array.length ix > 0) reads in
  (* Parts at one region of the result are one part. *)
  let reached = Array.make n 0 in
  List.iter
    (fun (_, ix) -> Array.iter (fun i -> reached.(i) <- reached.(i) + 1) ix)
    (List.sort_uniq compare read);
  let regions = List.for_all (fun (_, ix) -> is_region s ix) read in
  let apart = Array.for_all (fun k -> k <= 1) reached in
  let permuted = List.for_all (fun (sh, ix) -> permutes s sh ix) read in
  let pieces = regions && apart && (c.spot <> Cut || permuted) in
  let unread = Array.exists (( = ) 0) reached in
  let moving sh =
    List.filter (fun a -> sh.(a) > 1) (List.init (Array.length sh) Fun.id)
  in
  let joined (sh, ix) =
    is_region s ix
    && List.exists (fun a -> not (is_region s (fst (row sh ix a)))) (moving sh)
  in
  let opposite (sh, ix) =
    let step a = snd (row sh ix a) in
    let chain a b =
      step a * step b < 0 && Int.abs (step b) = Int.abs (step a) * sh.(a)
    in
    is_region s ix
    && List.exists (fun a -> List.exists (chain a) (moving sh)) (moving sh)
  in
  let on_cut = c.spot = Cut in
  cover "a part whose axes join before they split"
    ((not on_cut) && pieces && unread && List.exists joined read);
  cover "a part that joins axes read in opposite directions"
    ((not on_cut) && pieces && unread && List.exists opposite read);
  cover "a part that is no region, beside an element no part reads"
    ((not regions) && unread);
  cover "two different parts that share elements" (not apart);
  cover "parts of a cut operand that pass" (on_cut && pieces && unread);
  cover "a part of a cut operand whose axes are not its region's"
    (on_cut && regions && apart && (not permuted) && unread);
  let weight j o =
    match ((o * 7) + (j * 3)) mod 5 with 0 -> -0. | k -> Float.of_int k
  in
  let want = Array.make n (-0.) in
  List.iteri
    (fun j (_, ix) ->
      Array.iteri (fun o i -> want.(i) <- want.(i) +. weight j o) ix)
    reads;
  if not pieces then
    Array.iteri (fun i k -> if k = 0 then want.(i) <- want.(i) +. 0.) reached;
  let want = Array.map (fun w -> (Float.sign_bit w, w)) want in
  let f x =
    let y = moved c x in
    let term j p =
      let v = part_of c p y in
      let w = Array.init (Nx.numel v) (weight j) in
      let w = Nx.place (Nx.placement v) (Nx.create f64 (Nx.shape v) w) in
      Nx.sum (Nx.mul v w)
    in
    List.fold_left Nx.add
      (Nx.sum (Nx.mul x (Nx.full_like x (-0.))))
      (List.mapi term c.parts)
  in
  let check (type d) (p : d Nx.Placement.t) =
    let x = Nx.create f64 s (Array.init n (fun i -> Float.of_int (i + 1))) in
    let x = Nx.place p x in
    let got g = with_signs (Nx.place Nx.Host.on g) in
    equal ~msg:"eager" signed want (got (Rune.grad' f x));
    Compiled.set (Nx.Placement.devices p);
    let g = Rune.jit T.(tensor @-> returns tensor) (Rune.grad' f) in
    equal ~msg:"compiled" signed want (got (g x))
  in
  match c.spot with
  | On_host -> check Nx.Host.on
  | Whole -> check Operand.Two.on
  | Cut -> check (Operand.Two.split ~axis:0)

(* Parts that join axes of the result before they split over [x]'s, as row [0]
   of [[4; 6]] reshaped [[2; 3; 4]] reads [x[0:2]], a part that joins axes read
   in opposite directions, parts reversed along two axes, which join or do not,
   a part of an [x] with an axis of one element, and a part of a cut [x] whose
   axes join, which goes whole. *)
let moved_parts_examples =
  let part shape reshape ?(flips = []) parts =
    let perm = List.init (Array.length reshape) Fun.id in
    { spot = On_host; shape; reshape; perm; flips; parts = [ parts ] }
  in
  [
    part [| 4; 6 |] [| 2; 3; 4 |] [| (0, 1, 1); (0, 3, 1); (0, 4, 1) |];
    part [| 4; 6 |] [| 2; 3; 4 |] [| (1, 1, 1); (0, 3, 1); (0, 4, 1) |];
    part [| 2; 3; 4 |] [| 2; 2; 6 |] [| (1, 1, 1); (0, 2, 1); (0, 6, 1) |];
    part [| 4; 6 |] [| 2; 3; 2; 2 |]
      [| (0, 2, 1); (0, 3, 1); (0, 2, 1); (0, 1, 1) |];
    part [| 8 |] [| 4; 2 |] ~flips:[ 0 ] [| (1, 2, 1); (0, 2, 1) |];
    part [| 4; 6 |] [| 4; 6 |] ~flips:[ 0; 1 ] [| (1, 2, 1); (0, 6, 1) |];
    part [| 4; 6 |] [| 4; 6 |] ~flips:[ 0; 1 ] [| (1, 2, 1); (1, 3, 1) |];
    part [| 4; 1; 6 |] [| 4; 6 |] [| (1, 2, 1); (2, 3, 1) |];
    {
      (part [| 4; 6 |] [| 4; 3; 2 |] [| (0, 4, 1); (0, 2, 1); (0, 2, 1) |]) with
      spot = Cut;
    };
  ]

(* rune.mli's Sums: a construct whose function reads element 0 of [x], beside a
   read of element 1 outside it, each read's cotangent [-0.]. The construct
   contributes [+0.] to element 1, where the outer [-0.] sums to [+0.]. A switch
   whose index is read is its branch written out; compiled, its index is
   traced. *)
type construct_read = {
  construct : string;
  read :
    (Nx.host Nx.float64_t -> Nx.host Nx.float64_t) ->
    Nx.host Nx.float64_t ->
    Nx.host Nx.float64_t;
  eager : float;  (** Element 1's gradient. *)
  compiled : float;
}

let construct_reads =
  let carry r x =
    fst
      (Rune.scan'
         (fun c _ -> (Nx.add (Nx.zeros_like c) (r c), c))
         ~init:x (Nx.zeros f64 [| 1 |]))
  in
  [
    { construct = "none"; read = Fun.id; eager = -0.; compiled = -0. };
    {
      construct = "a switch";
      read =
        (fun r x ->
          Rune.cond'
            (Nx.less_s (Nx.get [ 1 ] x) 3.)
            (fun () -> r x)
            (fun () -> Nx.get [ 0 ] x));
      eager = -0.;
      compiled = 0.;
    };
    {
      construct = "a scan's carry";
      read = (fun r x -> Nx.get [ 0 ] (carry r x));
      eager = 0.;
      compiled = 0.;
    };
    {
      construct = "a remat";
      read = Rune.remat T.(tensor @-> returns tensor);
      eager = 0.;
      compiled = 0.;
    };
    {
      construct = "a compiled call";
      read = Rune.jit';
      eager = 0.;
      compiled = 0.;
    };
  ]

let construct_zeros c =
  Compiled.here ();
  let zeroed y = Nx.sum (Nx.mul y (Nx.full_like y (-0.))) in
  let f x =
    Nx.add
      (c.read (fun x -> zeroed (Nx.get [ 0 ] x)) x)
      (zeroed (Nx.get [ 1 ] x))
  in
  let x = v [| 1.; 2. |] in
  let want e = [| (true, -0.); (Float.sign_bit e, e) |] in
  equal ~msg:"eager" signed (want c.eager) (with_signs (Rune.grad' f x));
  equal ~msg:"compiled" signed (want c.compiled)
    (with_signs (Rune.jit' (Rune.grad' f) x))

(* Reads of regions

   Reads of an array by slices and by windows, each summed and scaled: an
   element's gradient is the sum of the scales of the reads that reach it, a
   term each time a read reaches it, the reads taken from the last back, as the
   transpose meets them, with no zero before the first, and [+0.] where none
   does. A read of windows that share elements contributes [+0.] to each element
   it does not reach. Scales of far magnitudes and zeros of both signs show the
   order of the sums and their signs, in bits, eagerly and compiled. Eagerly the
   cases draw the reads; compiled they draw the scales of one of a few programs
   of reads, each compiled once, which takes the scales as an argument, and each
   program runs too compiled once at its examples' scales as constants, which
   the compiler may fold. *)

type read = Slice of int * int * int | Windows of int * int
type reads = { n : int; reads : (read * float) list }

let pp_reads ppf { n; reads } =
  let pp_read ppf (r, c) =
    match r with
    | Slice (start, count, step) ->
        Format.fprintf ppf "%d from %d by %d, times %h" count start step c
    | Windows (size, step) ->
        Format.fprintf ppf "windows of %d by %d, times %h" size step c
  in
  let sep ppf () = Format.fprintf ppf "; " in
  Format.fprintf ppf "%d elements: %a" n
    (Format.pp_print_list ~pp_sep:sep pp_read)
    reads

let reads_gen =
  let open Gen in
  let slice n =
    if n = 0 then constant (Slice (0, 0, 1))
    else
      let* start = int_range 0 (n - 1)
      and+ step = of_list [ -2; -1; 1; 2; 3 ] in
      let most =
        if step > 0 then ((n - 1 - start) / step) + 1 else (start / -step) + 1
      in
      let+ count = int_range 0 most in
      Slice (start, count, step)
  in
  let windows =
    let+ size = int_range 1 3 and+ step = int_range 1 3 in
    Windows (size, step)
  in
  let scale = of_list [ 0x1p53; 1.; -0x1p53; -0.; 0.; 3.; -2. ] in
  let read n = pair (one_of [ slice n; windows ]) scale in
  let any =
    let* n = int_range 0 6 in
    let+ reads = list ~size:(int_range 1 4) (read n) in
    { n; reads }
  in
  (* Among others, one of the reads [any] draws least often: of two elements or
     more by a negative step, in one case in 15, or of windows that share
     elements, in one in 9. *)
  let rare =
    let* n = int_range 3 6 in
    let reversed =
      let* step = of_list [ -1; -2 ] in
      let* count = int_range 2 (((n - 1) / -step) + 1) in
      let+ start = int_range ((count - 1) * -step) (n - 1) in
      Slice (start, count, step)
    in
    let shared =
      let* size = int_range 2 (Int.min 3 (n - 1)) in
      let+ step = int_range 1 (Int.min (size - 1) (n - size)) in
      Windows (size, step)
    in
    let* one = pair (one_of [ reversed; shared ]) scale
    and+ others = list ~size:(int_range 0 3) (read n) in
    let+ reads = permutation (one :: others) in
    { n; reads }
  in
  (* A [-0.] read of the last element, which the transpose meets after two
     reads that overlap before it. *)
  let after_overlap =
    let* n = int_range 3 6 in
    let* c1 = int_range 2 (n - 1) and+ c2 = int_range 1 (n - 2) in
    let+ k1 = scale and+ k2 = scale in
    let one = (Slice (n - 1, 1, 1), -0.) in
    { n; reads = [ one; (Slice (0, c1, 1), k1); (Slice (1, c2, 1), k2) ] }
  in
  with_pp pp_reads (frequency [ (3, any); (1, after_overlap); (2, rare) ])

(* The elements a read reaches, an element once each time, and whether it
   reads windows that share elements. *)
let reached n = function
  | Slice (start, count, step) ->
      (List.init count (fun j -> start + (j * step)), false)
  | Windows (size, step) ->
      let windows = if size > n then 0 else ((n - size) / step) + 1 in
      let window w = List.init size (fun j -> (w * step) + j) in
      (List.concat (List.init windows window), windows > 1 && step < size)

let read_of n r x =
  match r with
  | Slice (start, 0, _) -> Nx.slice [ R (start, start) ] x
  | Slice (start, count, step) ->
      let last = start + ((count - 1) * step) in
      (* A stop past the axis's start, [-n - 1], counts from the end to
         [-1]. *)
      let stop =
        if step > 0 then last + 1 else if last = 0 then -n - 1 else last - 1
      in
      Nx.slice [ Rs (start, stop, step) ] x
  | Windows (size, step) -> Nx.sliding_window ~window:size ~step x

(* With [~covers:false], for a table, whose rows windtrap runs outside a
   property's law, the law marks no cover. *)
let regions_law ~covers ~how grad { n; reads } =
  let cover label c = if covers then cover label c in
  let element i =
    let term (r, k) =
      let at, shares = reached n r in
      match List.filter (( = ) i) at with
      | [] -> if shares then Some 0. else None
      | _ :: rest -> Some (List.fold_left (fun s _ -> s +. k) k rest)
    in
    let add s t =
      match (s, t) with
      | None, t -> t
      | s, None -> s
      | Some a, Some b -> Some (a +. b)
    in
    Option.value ~default:0.
      (List.fold_left (fun s r -> add s (term r)) None (List.rev reads))
  in
  let elements = List.init n Fun.id in
  let reaching i =
    List.filter (fun (r, _) -> List.mem i (fst (reached n r))) reads
  in
  let alone i =
    let e = element i in
    List.length (reaching i) = 1
    && List.length reads > 1 && e = 0. && Float.sign_bit e
  in
  let reversed = function Slice (_, c, s), _ -> c > 1 && s < 0 | _ -> false in
  cover "an element two reads reach"
    (List.exists (fun i -> List.length (reaching i) > 1) elements);
  cover "windows that share elements"
    (List.exists (fun (r, _) -> snd (reached n r)) reads);
  cover "a reversed slice" (List.exists reversed reads);
  cover "a negative zero of one read among others" (List.exists alone elements);
  (* An element only one [-0.] read reaches, which the transpose meets
     after two reads in different regions that share an element: each read
     after it in the program. *)
  let rec overlapped = function
    | [] -> false
    | a :: rest ->
        let shared b = a <> b && List.exists (fun e -> List.mem e b) a in
        List.exists shared rest || overlapped rest
  in
  let after_overlap i =
    let reaches (r, _) = List.mem i (fst (reached n r)) in
    match List.find_index reaches reads with
    | None -> false
    | Some k ->
        let later = List.filteri (fun j _ -> j > k) reads in
        alone i
        && (not (List.exists (fun (r, _) -> snd (reached n r)) reads))
        && overlapped (List.map (fun (r, _) -> fst (reached n r)) later)
  in
  cover "a negative zero of one read after two that overlap"
    (List.exists after_overlap elements);
  let x = Nx.create f64 [| n |] (Array.make n 1.) in
  let bits a = Array.map Int64.bits_of_float (Nx.to_array a) in
  let want = Array.map Int64.bits_of_float (Array.init n element) in
  equal ~msg:how (array int64) want (bits (grad x))

(* The reads' scaled sums, each scale a constant of the program. *)
let regions_f { n; reads } x =
  List.fold_left
    (fun s (r, k) -> Nx.add s (Nx.mul_s (Nx.sum (read_of n r x)) k))
    (Nx.scalar f64 0.) reads

let regions_eager r =
  regions_law ~covers:true ~how:"eager" (Rune.grad' (regions_f r)) r

(* A [-0.] read of the last element after two that overlap, which the generator
   draws in one case in 6. *)
let regions_eager_examples =
  [
    {
      n = 4;
      reads =
        [ (Slice (3, 1, 1), -0.); (Slice (0, 3, 1), 1.); (Slice (1, 2, 1), 3.) ];
    };
  ]

(* Programs of reads that reach each case the law covers, with the scales of
   their examples. *)
let region_programs =
  [|
    (0, [ (Slice (0, 0, 1), 1.); (Windows (1, 1), 1.) ]);
    (4, [ (Slice (0, 3, 1), -0.); (Slice (2, 2, 1), 0x1p53) ]);
    (5, [ (Windows (3, 1), 3.); (Slice (4, 3, -2), -2.) ]);
    (* A [-0.] read of the last element after two reads that overlap. *)
    (4, [ (Slice (3, 1, 1), -0.); (Slice (0, 3, 1), 1.); (Slice (1, 2, 1), 3.) ]);
    ( 6,
      [
        (Windows (2, 2), 0x1p53);
        (Slice (5, 6, -1), -0x1p53);
        (Windows (1, 3), -0.);
        (Slice (1, 2, 3), 1.);
      ] );
    (3, [ (Slice (1, 1, 1), -0.); (Windows (2, 3), 0.) ]);
  |]

(* A program's gradient, compiled once, of its scales [ks] and [x]. *)
let region_compiled =
  Array.map
    (fun (n, reads) ->
      lazy
        (Rune.jit
           T.(tensor @-> tensor @-> returns tensor)
           (fun ks x ->
             let f x =
               List.fold_left
                 (fun (s, j) (r, _) ->
                   let k = Nx.get [ j ] ks in
                   (Nx.add s (Nx.mul (Nx.sum (read_of n r x)) k), j + 1))
                 (Nx.scalar f64 0., 0)
                 reads
             in
             Rune.grad' (fun x -> fst (f x)) x)))
    region_programs

(* A program, and a scale for each of its reads. *)
let regions_drawn =
  let open Gen in
  let scale = of_list [ 0x1p53; 1.; -0x1p53; -0.; 0.; 3.; -2. ] in
  let reads (i, ks) =
    let n, reads = region_programs.(i) in
    { n; reads = List.map2 (fun (r, _) k -> (r, k)) reads ks }
  in
  with_pp
    (fun ppf c -> pp_reads ppf (reads c))
    (let* i = int_range 0 (Array.length region_programs - 1) in
     let+ ks =
       list ~size:(constant (List.length (snd region_programs.(i)))) scale
     in
     (i, ks))

let regions_examples =
  List.init (Array.length region_programs) (fun i ->
      (i, List.map snd (snd region_programs.(i))))

(* Each program at its examples' scales, compiled once with the scales as
   constants, which the compiler may fold into the cotangent's sums. *)
let regions_constant_rows =
  List.map (fun (n, reads) -> { n; reads }) (Array.to_list region_programs)

let regions_constant r =
  Compiled.here ();
  regions_law ~covers:false ~how:"compiled, constant scales"
    (Rune.jit T.(tensor @-> returns tensor) (Rune.grad' (regions_f r)))
    r

let regions_jit (i, ks) =
  Compiled.here ();
  let n, reads = region_programs.(i) in
  let reads = List.map2 (fun (r, _) k -> (r, k)) reads ks in
  let g =
    Lazy.force region_compiled.(i)
      (Nx.create f64 [| List.length ks |] (Array.of_list ks))
  in
  regions_law ~covers:true ~how:"compiled" g { n; reads }

(* Reads of one array that all share an element, as an erosion's taps: [n]
   reads of [n] elements of [2n], each starting one further, all holding
   element [n - 1]. The gradient applies a few operations a read, at most
   [16 n], and an element's gradient counts the reads of it. *)
let overlapping_law n =
  cover "eight reads or more" (n >= 8);
  let x = Nx.ones f64 [| 2 * n |] in
  let f x =
    List.fold_left
      (fun acc i -> Nx.add acc (Nx.sum (Nx.slice [ R (i, i + n) ] x)))
      (Nx.scalar f64 0.) (List.init n Fun.id)
  in
  let applied = ref 0 in
  let rule (type r) _ ~by (op : r Nx.Prim.t) : r =
    incr applied;
    Nx.Prim.eval ~by op
  in
  let g =
    Nx.Prim.interpret ~name:"test.operations" Extent rule (fun _ ->
        Rune.grad' f x)
  in
  at_most ~msg:"operations" int ~than:(16 * n) !applied;
  equal ~msg:"the gradient" floats
    (Array.init (2 * n) (fun j -> Float.of_int (min (j + 1) ((2 * n) - 1 - j))))
    (Nx.to_array g)

(* A truncated normal over [[0, inf]] does not move with its upper bound,
   whose masses' unselected branches meet a zero cotangent with no infinite
   factor. A draw's tangent through a broadcast bound, which a tangent of
   distinct elements moves, is its tangent through the bound's copy. *)
let test_draws () =
  let lower = Nx.zeros f64 [| 8 |] in
  let over upper = Nx.Rng.truncated_normal ~key:(Nx.Rng.key 3) lower upper in
  equal ~msg:"at an infinite upper bound" floats (Array.make 8 0.)
    (Nx.to_array
       (Rune.grad' (fun u -> Nx.sum (over u)) (Nx.full f64 [| 8 |] infinity)));
  let upper = Nx.full f64 [| 8 |] 2. in
  let from lower = Nx.Rng.truncated_normal ~key:(Nx.Rng.key 5) lower upper in
  let bound = Nx.broadcast_to [| 8 |] (Nx.scalar f64 (-1.)) in
  let t = v (Array.init 8 (fun i -> Float.of_int (i - 3))) in
  equal ~msg:"through a broadcast lower bound" floats
    (Nx.to_array (snd (Rune.jvp' from (Nx.copy bound) t)))
    (Nx.to_array (snd (Rune.jvp' from bound t)))

(* Dirichlet draws

   A dirichlet draw is its gamma draws' row ratios, [x_j = G_j / Σ G], from
   the same key, whose rounds it shares, so in its concentrations its tangent
   is [x_j (δ_j - Σ_k x_k δ_k)], [δ_j = G'_j / G_j] the logarithmic tangent of
   gamma draw [j], and a row's tangents sum to zero. The reference is formed
   in float64 from the gamma draws and their tangents at the draw's dtype.

   The tolerances, [u] the dtype's unit roundoff and [γ(k) = k u / (1 - k
   u)] as rune.mli's Reductions section defines it. The draw computes [x'_j
   = e'_j / d - x_j fs' / d], [e'_j = x_j d (δ_j - δ_t)] the tangent of term
   [j], [t] the row's greatest, and [fs' = Σ e'_k] a float sum, which errs by
   up to [γ(n - 1) Σ |e'_k|] in any order of addition, so by
   [γ(n - 1) x_j S], [S = Σ_k x_k |δ_k - δ_t|], in [x'_j]. Each [e'_j] and
   [δ_j] also rounds its own terms, of the scale [Q = max_k |δ_k| + |s'/s|
   max_k |log G_k|], the logarithms' scale [s] the least of 1 and the row's
   concentrations and [s'] its tangent. [32u Q x_j] is a chosen allowance
   for those roundings, which [Q] need not bound term by term: measured over
   300 cases, an element erred by at most [1.8u max_k |δ_k|]. So element
   [j] is held within [x_j (γ(n - 1) S + 32u Q)] and a row's sum of
   tangents within the sum of these.

   The gradient pairs with a tangent as the cotangent [w] pairs with the
   tangent's image. The forward side errs by [Σ_j |w_j| x_j (γ(n - 1) S +
   32u Q)]. The reverse pass adds float sums over the row: [W = Σ_k w_k
   x_k], whose error moves the pairing by [γ(n - 1) S Σ_k |w_k| x_k]; and
   the cotangents of the row's greatest [z_t], of [s] through the quotient
   [(z_j - z_t) / s] and of [s] through [z_j = s log G_j], sums of terms
   [x_j (w_j - W)] times [1], [log G_j - log G_t] and [log G_j], over [s],
   which cancel exactly. They err by [γ(n - 1)] of their terms' magnitude
   and meet the tangents [z'_t = s' log G_t + s δ_t] and [s'], so by
   [γ(n - 1) Σ_j x_j |w_j - W| (|δ_t| + |s'/s| (|log G_t| + |log G_j -
   log G_t| + |log G_j|))] at most, below [8 γ(n - 1) Q Σ_j |w_j| x_j]
   since [Σ_j x_j |w_j - W| <= 2 Σ_j x_j |w_j|]. With the reverse pass's
   own roundings as the forward one's, the pairings agree within
   [2 Σ_j |w_j| x_j (γ(n - 1) (S + 4Q) + 32u Q)]. *)
type dirichlet_case = { dkey : int; wide : bool; len : int; seed : int }

(* Rows of one, of two and past a tile of 1024 terms, at either dtype. *)
let dirichlet_lens = [ 1; 2; 1025 ]

let dirichlet_gen =
  let open Gen in
  let pp ppf c =
    Format.fprintf ppf "key %d, %s, rows of %d, seed %d" c.dkey
      (if c.wide then "float64" else "float32")
      c.len c.seed
  in
  with_pp pp
    (let+ dkey = int
     and+ wide = bool
     and+ len = of_list dirichlet_lens
     and+ seed = int in
     { dkey; wide; len; seed })

(* Each dtype and row length at fixed keys, so every run draws each. *)
let dirichlet_examples =
  List.concat_map
    (fun wide ->
      List.map (fun len -> { dkey = len; wide; len; seed = 7 }) dirichlet_lens)
    [ false; true ]

(* Each dtype and row length is a program of its own, whose tangent and gradient
   take about 3 s to compile, 6 s past a tile. So the compiled side is held at
   float64 on rows past a tile, whose allowance float64 keeps tight, and at
   float32 on rows of two; every case holds the eager side. *)
let compiled_at c = if c.wide then c.len > 1024 else c.len = 2

(* A draw's tangent and its weighted sum's gradient, compiled once for each
   dtype as one program: a draw's key, concentrations, tangent and weights are
   arguments, so the cases of one shape share a variant. *)
let compiled () =
  Rune.jit
    T.(
      Nx.Rng.ptree @-> tensor @-> tensor @-> tensor
      @-> returns (pair (pair tensor tensor) tensor))
    (fun key a t w ->
      let draw a = Nx.Rng.dirichlet ~key a in
      (Rune.jvp' draw a t, Rune.grad' (fun a -> Nx.sum (Nx.mul w (draw a))) a))

let dirichlet_law_at (type s) (dt : (float, s) Nx.dtype) u compiled c =
  let key = Nx.Rng.key c.dkey in
  let st = Random.State.make [| c.seed |] in
  let rows = 3 in
  let size = rows * c.len in
  let s = [| rows; c.len |] in
  let a =
    Nx.create dt s
      (Array.init size (fun _ -> 0.5 +. Random.State.float st 19.5))
  in
  let t = Nx.create dt s (spread (Random.State.float st 6.) size) in
  let w = Nx.create dt s (spread (Random.State.float st 6.) size) in
  let draw a = Nx.Rng.dirichlet ~key a in
  let wide x = Nx.to_array (Nx.cast f64 x) in
  let bits x = Array.map Int64.bits_of_float x in
  let x, dx = Rune.jvp' draw a t in
  equal ~msg:"primal" (array int64) (bits (wide (draw a))) (bits (wide x));
  let g, dg = Rune.jvp' (fun a -> Nx.Rng.gamma ~key a) a t in
  let x = wide x and dx = wide dx and g = wide g and dg = wide dg in
  let delta = Array.mapi (fun i gi -> dg.(i) /. gi) g in
  let row r = Array.init c.len (fun j -> (r * c.len) + j) in
  let fold r f = Array.fold_left (fun m i -> f m i) 0. (row r) in
  let mean r = fold r (fun m i -> m +. (x.(i) *. delta.(i))) in
  let top r =
    Array.fold_left (fun t i -> if x.(i) > x.(t) then i else t) (r * c.len)
      (row r)
  in
  let as_ = wide a and ts = wide t in
  (* [s'/s] for row [r]: [s] is its least concentration where that is below
     1, which every row here has unless all are, else 1. *)
  let scale_tangent r =
    let m =
      Array.fold_left
        (fun m i -> if as_.(i) < as_.(m) then i else m)
        (r * c.len) (row r)
    in
    if as_.(m) < 1. then ts.(m) /. as_.(m) else 0.
  in
  let gamma_ k = Float.of_int k *. u /. (1. -. (Float.of_int k *. u)) in
  (* [(S, Q)] for row [r]. *)
  let per r =
    let dt = delta.(top r) in
    let s = fold r (fun m i -> m +. (x.(i) *. Float.abs (delta.(i) -. dt))) in
    let q =
      fold r (fun m i -> Float.max m (Float.abs delta.(i)))
      +. Float.abs (scale_tangent r)
         *. fold r (fun m i -> Float.max m (Float.abs (log g.(i))))
    in
    (s, q)
  in
  let sq = Array.init rows per in
  let g = gamma_ (c.len - 1) in
  (* [γ(n - 1) S + 32u Q] for row [r], an element's tangent's allowance. *)
  let per = Array.map (fun (s, q) -> (g *. s) +. (32. *. u *. q)) sq in
  (* [γ(n - 1) (S + 4Q) + 32u Q] for row [r], the pairing's. *)
  let paired =
    Array.map (fun (s, q) -> (g *. (s +. (4. *. q))) +. (32. *. u *. q)) sq
  in
  let within ~msg y =
    for r = 0 to rows - 1 do
      let p = per.(r) in
      Array.iter
        (fun i ->
          let want = x.(i) *. (delta.(i) -. mean r) in
          at_most ~msg float_exact ~than:(x.(i) *. p)
            (Float.abs (y.(i) -. want)))
        (row r);
      at_most
        ~msg:(msg ^ ": a row's tangents' sum")
        float_exact
        ~than:(fold r (fun m i -> m +. (x.(i) *. p)))
        (Float.abs (fold r (fun m i -> m +. y.(i))))
    done
  in
  within ~msg:"eager" dx;
  let compiled = if compiled_at c then Some (compiled key a t w) else None in
  Option.iter
    (fun ((cx, cdx), _) ->
      equal ~msg:"compiled primal" (array int64) (bits x) (bits (wide cx));
      within ~msg:"compiled" (wide cdx))
    compiled;
  let loss a = Nx.sum (Nx.mul w (draw a)) in
  let ws = wide w in
  let allowed =
    2.
    *. Array.fold_left ( +. ) 0.
         (Array.init size (fun i ->
              Float.abs ws.(i) *. x.(i) *. paired.(i / c.len)))
  in
  let pairs ~msg gr =
    let lhs = ref 0. and rhs = ref 0. in
    Array.iteri
      (fun i gi ->
        lhs := !lhs +. (gi *. ts.(i));
        rhs := !rhs +. (ws.(i) *. dx.(i)))
      gr;
    at_most ~msg float_exact ~than:allowed (Float.abs (!lhs -. !rhs))
  in
  pairs ~msg:"gradient" (wide (Rune.grad' loss a));
  Option.iter (fun (_, cg) -> pairs ~msg:"compiled gradient" (wide cg)) compiled

let dirichlet_law =
  let c32 = compiled () and c64 = compiled () in
  fun c ->
    Compiled.here ();
    cover "float32" (not c.wide);
    cover "float64" c.wide;
    cover "a row of one" (c.len = 1);
    cover "a row of two" (c.len = 2);
    cover "a row past a tile of 1024 terms" (c.len > 1024);
    cover "compiled at float32" (compiled_at c && not c.wide);
    cover "compiled at float64" (compiled_at c && c.wide);
    if c.wide then dirichlet_law_at f64 0x1p-53 c64 c
    else dirichlet_law_at Nx.float32 0x1p-24 c32 c

(* At fixed keys and concentrations, away from the edges where a gamma draw
   takes another round, the gradient of a weighted sum of a draw agrees with
   central differences, eager and compiled. The compiled loss takes the key as
   an argument, so the rows, of one length, share its program. *)
let test_dirichlet_differences () =
  Compiled.here ();
  let n = 8 in
  let w = Nx.create f64 [| 1; n |] (spread 0.4 n) in
  let loss key a = Nx.sum (Nx.mul w (Nx.Rng.dirichlet ~key a)) in
  let compiled = Rune.jit T.(Nx.Rng.ptree @-> tensor @-> returns tensor) loss in
  List.iter
    (fun (k, conc) ->
      let key = Nx.Rng.key k in
      let a = Nx.create f64 [| 1; n |] conc in
      let msg = Printf.sprintf "key %d" k in
      equal ~msg (result unit string) (Ok ())
        (Rune.check_grads T.tensor (loss key) a);
      equal ~msg:(msg ^ ", compiled") (result unit string) (Ok ())
        (Rune.check_grads T.tensor (compiled key) a))
    [
      (3, [| 0.7; 2.; 5.; 1.3; 3.1; 0.8; 6.5; 1.9 |]);
      (11, [| 4.; 0.9; 12.; 3.5; 1.1; 7.; 2.2; 6. |]);
      (29, [| 1.5; 9.; 2.7; 0.6; 4.4; 1.2; 8.; 3.3 |]);
    ]

(* Interface *)

(* An integer parameter's gradient, and an unused one's, are zero. *)
let test_zero_gradients () =
  let n = Nx.create Nx.int32 [| 2 |] [| 3l; 4l |] in
  let gx, gn =
    Rune.grad
      T.(pair tensor tensor)
      (fun (x, n) -> Nx.sum (Nx.mul x (Nx.cast f64 n)))
      (v [| 1.; 2. |], n)
  in
  equal ~msg:"through an integer" floats [| 3.; 4. |] (Nx.to_array gx);
  equal ~msg:"an integer parameter" (array int32) [| 0l; 0l |] (Nx.to_array gn);
  equal ~msg:"an unused parameter" signed
    [| (false, 0.) |]
    (with_signs (Rune.grad' (fun _ -> Nx.sum (v [| 7. |])) (v [| 1. |])));
  let w = v [| 1.; -2. |] in
  equal ~msg:"a parameter the objective captures" signed
    [| (false, 0.); (false, 0.) |]
    (with_signs (Rune.grad' (fun _ -> Nx.sum (Nx.mul w w)) w))

(* An objective of one element is a scalar whatever its shape. *)
let test_one_element () =
  let x = v [| 1.; -2. |] in
  let g s = Nx.to_array (Rune.grad' (fun x -> Nx.reshape s (Nx.sum x)) x) in
  equal ~msg:"of shape [1]" floats [| 1.; 1. |] (g [| 1 |]);
  equal ~msg:"of shape [1; 1]" floats [| 1.; 1. |] (g [| 1; 1 |])

(* One forward and one backward pass give the value and grad's gradient. *)
let test_value_and_grad () =
  let runs = ref 0 in
  let f (x, y) =
    incr runs;
    Nx.sum (Nx.mul x (Nx.sin y))
  in
  let args = (v [| 0.5; -1. |], v [| 2.; 0.25 |]) in
  let y, (gx, gy) = Rune.value_and_grad (two ()) f args in
  equal ~msg:"f's runs" int 1 !runs;
  let gx', gy' = Rune.grad (two ()) f args in
  equal ~msg:"value" bits_t (bits (f args)) (bits y);
  equal ~msg:"gradient" (pair bits_t bits_t)
    (bits gx', bits gy')
    (bits gx, bits gy)

let test_aux () =
  let y, g, aux =
    Rune.value_and_grad_aux T.tensor T.tensor
      (fun x -> (Nx.sum (Nx.sin x), Nx.cos x))
      (v [| 0.5 |])
  in
  equal ~msg:"value" floats
    [| Float.sin 0.5 |]
    (Nx.to_array (Nx.reshape [| 1 |] y));
  equal ~msg:"gradient" floats [| Float.cos 0.5 |] (Nx.to_array g);
  equal ~msg:"aux" floats [| Float.cos 0.5 |] (Nx.to_array aux)

exception Inside

(* An exception the function raises passes through each transformation
   unchanged, at the call. *)
let test_exception () =
  let x = v [| 1.; 2. |] and f _ = raise Inside in
  raises ~msg:"grad" Inside (fun () -> Rune.grad' (fun x -> Nx.sum (f x)) x);
  raises ~msg:"value_and_grad" Inside (fun () ->
      Rune.value_and_grad' (fun x -> Nx.sum (f x)) x);
  raises ~msg:"vjp" Inside (fun () -> Rune.vjp' f x);
  raises ~msg:"linearize" Inside (fun () ->
      Rune.linearize T.tensor T.tensor f x);
  raises ~msg:"linear_transpose" Inside (fun () ->
      Rune.linear_transpose T.tensor T.tensor f x x)

(* A pullback runs no part of [f] again, gives its own memory, and may be
   applied any number of times. *)
let test_pullback () =
  let runs = ref 0 in
  let f x =
    incr runs;
    Nx.mul x (Nx.sin x)
  in
  let w = v [| 3.; 4. |] in
  let _, pullback = Rune.vjp' f (v [| 1.; 2. |]) in
  let first = bits (pullback w) in
  ignore (Nx.add (Nx.donate (pullback w)) w);
  equal ~msg:"applied again" bits_t first (bits (pullback w));
  equal ~msg:"f's runs" int 1 !runs

let test_int_cotangent () =
  let w = v [| 3.; 4. |] in
  let _, pullback =
    Rune.vjp T.tensor
      T.(pair tensor tensor)
      (fun x -> (Nx.sin x, Nx.cast Nx.int32 x))
      (v [| 1.; 2. |])
  in
  equal ~msg:"an integer cotangent is ignored" bits_t
    (bits (pullback (w, Nx.zeros Nx.int32 [| 2 |])))
    (bits (pullback (w, Nx.create Nx.int32 [| 2 |] [| 5l; -3l |])))

(* One array at two leaves gets one result per visit. *)
let test_two_leaves () =
  let xs = [| 0.5; -2. |] in
  let x = v xs in
  let f (a, b) = Nx.mul a (Nx.sin b) in
  let sin = Array.map Float.sin xs in
  let x_cos = Array.map (fun x -> x *. Float.cos x) xs in
  equal ~msg:"grad" floats (Array.append sin x_cos)
    (both (Rune.grad (two ()) (fun ab -> Nx.sum (f ab)) (x, x)));
  let _, pullback = Rune.vjp (two ()) T.tensor f (x, x) in
  equal ~msg:"vjp" floats (Array.append sin x_cos)
    (both (pullback (Nx.ones_like x)))

(* Cotangents given as they stand

   The transpose of a sum gives each term the cotangent itself, whichever terms
   share it: each gradient is memory of its own, which its donation may write
   over, and the cotangent the pullback was given lives on. Each case is a
   function of two values and its pullback's results at [w]. *)
let given_c = [| 0.25; -3. |]

let given =
  let c () = v given_c and neg = Array.map Float.neg and zero = [| 0.; 0. |] in
  let padded a = Nx.slice [ R (1, 3) ] (Nx.pad [| (1, 1) |] 0. a) in
  let scaled w = Array.map2 (fun w c -> (w *. c) +. w) w given_c in
  [
    ("a constant", (fun (a, _) -> Nx.add a (c ())), fun w -> (w, zero));
    ("a scalar", (fun (a, _) -> Nx.add_s a 1.), fun w -> (w, zero));
    ("two terms", (fun (a, b) -> Nx.add a b), fun w -> (w, w));
    ("a difference", (fun (a, b) -> Nx.sub a b), fun w -> (w, neg w));
    ( "a term twice",
      (fun (a, _) -> Nx.add a a),
      fun w -> (Array.map2 ( +. ) w w, zero) );
    ( "a term and its product",
      (fun (a, b) -> Nx.add (Nx.mul a (c ())) (Nx.add a b)),
      fun w -> (scaled w, w) );
    ( "terms that cancel",
      (fun (a, b) -> Nx.add a (Nx.sub b a)),
      fun w -> (zero, w) );
    ("a padded term", (fun (a, b) -> Nx.add (padded a) b), fun w -> (w, w));
  ]

let test_given (_, f, law) =
  let ws = [| 3.; -5. |] in
  let x = (v [| 1.; 2. |], v [| -4.; 0.5 |]) and w = v ws in
  let a, b = law ws in
  let expected = Array.append a b in
  let check msg g = equal ~msg (array float_exact) expected (both g) in
  let _, pullback = Rune.vjp (two ()) T.tensor f x in
  let a, b = pullback w in
  fresh ~msg:"a gradient is its own" a;
  ignore (Nx.mul_s (Nx.donate a) 7.);
  check "a gradient beside one written over" (fst (pullback w), b);
  equal ~msg:"the cotangent" (array float_exact) ws (Nx.to_array w);
  let a', b' = law [| 3.; 3. |] in
  let repeated = pullback (Nx.broadcast_to [| 2 |] (v [| 3. |])) in
  equal ~msg:"at one element repeated" (array float_exact) (Array.append a' b')
    (both repeated);
  fresh ~msg:"its gradient is its own" (fst repeated);
  let grad_at w = Rune.grad (two ()) (fun x -> Nx.sum (Nx.mul w (f x))) in
  let fn = T.(two () @-> returns (two ())) in
  check "grad" (grad_at w x);
  let lanes x = Nx.stack [ x; x ] and lane x = Nx.get [ 1 ] x in
  let a, b = Rune.vmap fn (grad_at w) (lanes (fst x), lanes (snd x)) in
  check "a lane of vmap of grad" (lane a, lane b);
  (* One gradient written over where it is computed, beside the other. *)
  let over x =
    let a, b = grad_at w x in
    (Nx.mul_s (Nx.donate a) 2., b)
  in
  let halved (a, b) = (Nx.mul_s a 0.5, b) in
  check "one donated" (halved (over x));
  let a, b = Rune.vmap fn over (lanes (fst x), lanes (snd x)) in
  check "one donated under vmap" (halved (lane a, lane b));
  (* The gradient is linear in [w], so its tangent along [w] is itself. *)
  let along w = grad_at w x in
  let ones = v [| 1.; 1. |] in
  check "jvp of grad" (snd (Rune.jvp T.tensor (two ()) along ones w));
  Compiled.here ();
  check "jit of grad" (Rune.jit fn (grad_at w) x);
  check "one donated under jit" (halved (Rune.jit fn over x))

(* A gradient whose computation ends with a contraction's axes moved back is a
   value of its own. *)
let test_contraction_fresh () =
  let a = Nx.create f64 [| 2; 3 |] [| 1.; 2.; 3.; 4.; 5.; 6. |] in
  let pattern = Nx.Pattern.v "k i, k j -> i j | k" in
  let b = Nx.create f64 [| 2; 2 |] [| 1.; -1.; 2.; 0.5 |] in
  fresh ~msg:"in C order from offset 0"
    (Rune.grad' (fun a -> Nx.sum (Nx.contract f64 pattern a b)) a)

(* The gradient through [Nx_quant.apply] of a Q8_0, Q6_K or Q4_K weight, whose
   scales are float16 values read from its bytes, by float32 rows: in the input,
   the cotangent by the decoded weight, its product, bit for bit; in the weight,
   zero, as an integer array's is, its tangent stopped by the bitcasts from its
   bytes. *)
let test_quantised format () =
  let n = 6 and m = 3 in
  let w = Quants.weight format ~rows:n ~blocks:2 in
  let k = 2 * Quants.block_values format in
  let f32 = Nx.float32 in
  let x = Nx.create f32 [| m; k |] (spread 0.3 (m * k)) in
  let c = Nx.create f32 [| m; n |] (spread 1.1 (m * n)) in
  let loss (w, x) = Nx.sum (Nx.mul c (Nx_quant.apply w x)) in
  let params = Nx.Ptree.(pair (v Nx_quant.walk) tensor) in
  let gw, gx = Rune.grad params loss (w, x) in
  equal ~msg:"in the input" bits_t
    (bits (Nx.matmul c (Nx_quant.dequant f32 w)))
    (bits gx);
  let zero t = Array.for_all (( = ) 0) (Nx.to_array t) in
  match (w, gw) with
  | Nx_quant.Blocks { format; _ }, Nx_quant.Blocks { format = f; blocks }
    when f = format ->
      is_true ~msg:"in the weight" (zero blocks)
  | _ -> fail "the gradient is of another format"

(* The gradient through [Nx_quant.apply] of a Q4_K weight whose matrices rows of
   bfloat16 share, a product the derivative computes at the call, which sums the
   decoded values: in the input, within {!Nx.contract}'s bound of the cotangent
   by the decoded weight and one rounding to bfloat16; in the weight, zero. *)
let test_quantised_q4_k () =
  let n = 6 and m = 3 in
  let w = Quants.weight Quants.Q4_K ~rows:n ~blocks:2 in
  let k = 2 * Quants.block_values Quants.Q4_K in
  let bf16 = Nx.bfloat16 and f64 t = Nx.cast Nx.float64 t in
  let x = Nx.cast bf16 (Nx.create Nx.float32 [| m; k |] (spread 0.3 (m * k))) in
  let c = Nx.cast bf16 (Nx.create Nx.float32 [| m; n |] (spread 1.1 (m * n))) in
  let loss (w, x) = Nx.sum (Nx.mul c (Nx_quant.apply w x)) in
  let params = Nx.Ptree.(pair (v Nx_quant.walk) tensor) in
  let gw, gx = Rune.grad params loss (w, x) in
  let v = Nx_quant.dequant Nx.float64 w in
  let exact = Nx.to_array (Nx.matmul (f64 c) v) in
  let mass = Nx.to_array (Nx.matmul (Nx.abs (f64 c)) (Nx.abs v)) in
  (* [γ(n + 2, 2u)], [u] float32's unit roundoff, and bfloat16's unit
     roundoff. *)
  let g =
    let nu = Float.of_int (n + 2) *. 0x1p-23 in
    nu /. (1. -. nu)
  and u = 0x1p-8 in
  let gx = Nx.to_array (f64 gx) in
  Array.iteri
    (fun i e ->
      at_most
        ~msg:(Printf.sprintf "in the input at %d" i)
        float_exact
        ~than:((g +. (u *. (1. +. g))) *. mass.(i))
        (Float.abs (gx.(i) -. e)))
    exact;
  match gw with
  | Nx_quant.Blocks { format = Q4_K; blocks } ->
      equal ~msg:"in the weight" (array int)
        (Array.make (Nx.numel blocks) 0)
        (Nx.to_array blocks)
  | _ -> fail "the gradient is of another format"

(* Double-word numbers ([nx.wide]): the high word of a result has the derivative
   of the operation on real numbers, at the points where the low word is zero,
   the result is zero or an integer ends. *)

type wide = {
  wide : string;
  f : Nx.host Nx.float64_t -> (Nx.float64_elt, Nx.host) Nx_wide.t;
  at : float array;
  slope : float; (* The derivative in each element. *)
}

let wide_cases =
  let three = Nx.scalar Nx.float64 3. in
  let past x lo = Nx_wide.v ~lo (Nx.scalar Nx.float64 x) in
  let p = 0x1p53 in
  [
    { wide = "a zero low word"; f = past 3.; at = [| 0. |]; slope = 1. };
    {
      wide = "a difference that is zero";
      f = (fun lo -> Nx_wide.sub (past 3. lo) (Nx_wide.v three));
      at = [| 0. |];
      slope = 1.;
    };
    {
      wide = "a product that is zero";
      f = (fun lo -> Nx_wide.mul (past 0. lo) (Nx_wide.v three));
      at = [| 0. |];
      slope = 3.;
    };
    {
      wide = "a quotient that is zero";
      f =
        (fun lo ->
          Nx_wide.div (past 0. lo) (Nx_wide.v (Nx.scalar Nx.float64 4.)));
      at = [| 0. |];
      slope = 0.25;
    };
    {
      wide = "the floor of an integer";
      f = (fun x -> Nx_wide.floor (Nx_wide.v x));
      at = [| 3. |];
      slope = 0.;
    };
    {
      wide = "the fraction of an integer";
      f = (fun x -> Nx_wide.(sub (v x) (floor (v x))));
      at = [| 3. |];
      slope = 1.;
    };
    (* The words cancel, and the same tree of their rounded high words gives
       [-1]. *)
    {
      wide = "a sum that is zero where its floats' is not";
      f = (fun x -> Nx_wide.sum (Nx_wide.v x));
      at = [| p; -.p; 1.; 0.; 1.; 0.; -2.; 0. |];
      slope = 1.;
    };
  ]

let test_wide c =
  let n = Array.length c.at in
  let x = Nx.create Nx.float64 [| n |] c.at in
  let g = Rune.grad' (fun x -> Nx.sum (Nx_wide.hi (c.f x))) x in
  equal (array float_exact) (Array.make n c.slope) (Nx.to_array g)

(* An init through [Nx_quant.apply]: its gradient is the cotangent summed
   along the rows it broadcasts over; mapped over its lanes, each lane is
   its product alone, the lanes' rows few enough that nx.cpu sums the
   mapped product in lane order; compiled at float32, where the products'
   sum is already in the dtype, it is the compiled product plus the
   init. *)
let test_quantised_init () =
  Compiled.here ();
  let n = 6 and m = 2 and lanes = 3 in
  let w = Quants.weight Quants.Q8_0 ~rows:n ~blocks:2 in
  let k = 2 * Quants.block_values Quants.Q8_0 in
  let f32 = Nx.float32 in
  let x = Nx.create f32 [| m; k |] (spread 0.3 (m * k)) in
  let c = Nx.create f32 [| m; n |] (spread 1.1 (m * n)) in
  let b = Nx.create f32 [| n |] (spread 2.3 n) in
  let product b = Nx_quant.apply ~init:b w x in
  equal ~msg:"grad" bits_t
    (bits (Nx.sum ~axes:[ 0 ] c))
    (bits (Rune.grad' (fun b -> Nx.sum (Nx.mul c (product b))) b));
  let bs = Nx.create f32 [| lanes; n |] (spread 0.7 (lanes * n)) in
  equal ~msg:"vmap" bits_t
    (bits
       (Nx.stack ~axis:0
          (List.init lanes (fun l -> product (Nx.get [ l ] bs)))))
    (bits (Rune.vmap' product bs));
  let jit f = Rune.jit' f x in
  equal ~msg:"jit" bits_t
    (bits (Nx.add (jit (Nx_quant.apply w)) b))
    (bits (jit (Nx_quant.apply ~init:b w)))

(* nx_quant.mli: an expert product of a Q4_K stack, for fewer positions than
   experts, gives the same bits computed now, which gathers the matrices its ids
   name, as traced by a derivative, whose primal reads the whole stack. *)
let test_quantised_q4_k_routed () =
  let e = 16 and n = 6 and m = 4 in
  let w = Quants.weight Quants.Q4_K ~rows:(e * n) ~blocks:2 in
  let blocks =
    match w with
    | Nx_quant.Blocks { format = Q4_K; blocks } -> blocks
    | _ -> assert false
  in
  let stack =
    Nx_quant.blocks Q4_K (Nx.reshape [| e; n; Nx.dim 1 blocks |] blocks)
  in
  let k = 2 * Quants.block_values Quants.Q4_K in
  let x = Nx.create Nx.float32 [| m; k |] (spread 0.3 (m * k)) in
  let ids = Nx.create Nx.int64 [| m |] [| 3L; 16L; 0L; 11L |] in
  let product x = Nx_quant.apply_experts ~ids stack x in
  let traced, _ = Rune.vjp' product x in
  equal bits_t (bits (product x)) (bits traced)

(* The gradient through [Nx.matmul_segments] from an [init], at float64: in
   [init], in [x], in [w] and in biases gathered by id as [init], it agrees with
   finite differences, and in [init] it is the cotangent, at a position out of
   range too. *)
type rows_init = { e : int; k : int; n : int; ids : int array; seed : float }

let rows_init_gen =
  let open Gen in
  with_pp
    (fun ppf c ->
      Format.fprintf ppf "%d matrices of %d by %d, ids [%s], seed %g" c.e c.k
        c.n
        (String.concat "; " (Array.to_list (Array.map string_of_int c.ids)))
        c.seed)
    (let* e = int_range 1 3 in
     let+ k = int_range 1 3
     and+ n = int_range 1 2
     and+ ids = array ~size:(int_range 1 4) (int_range (-1) e)
     and+ seed = of_list [ 0.3; 1.1; 2.3 ] in
     { e; k; n; ids; seed })

let rows_init_law c =
  let p = Array.length c.ids in
  let f64 = Nx.float64 in
  let made shape seed =
    Nx.create f64 shape
      (spread (c.seed +. seed) (Array.fold_left ( * ) 1 shape))
  in
  let outside i = i < 0 || i >= c.e in
  cover "a position out of range" (Array.exists outside c.ids);
  cover "every position in range" (not (Array.exists outside c.ids));
  cover "one matrix" (c.e = 1);
  let ids = Nx.create Nx.int64 [| p |] (Array.map Int64.of_int c.ids) in
  let x = made [| p; c.k |] 0. and w = made [| c.e; c.k; c.n |] 0.4 in
  let init = made [| p; c.n |] 0.8 and weights = made [| p; c.n |] 1.2 in
  let loss y = Nx.sum (Nx.mul weights (Nx.mul y y)) in
  let agrees msg f at =
    equal ~msg (result unit string) (Ok ()) (Rune.check_grads T.tensor f at)
  in
  agrees "in init" (fun i -> loss (Nx.matmul_segments ~init:i ids x w)) init;
  agrees "in x" (fun x -> loss (Nx.matmul_segments ~init ids x w)) x;
  agrees "in w" (fun w -> loss (Nx.matmul_segments ~init ids x w)) w;
  equal ~msg:"init's gradient is the cotangent" bits_t (bits weights)
    (bits
       (Rune.grad'
          (fun i ->
            Nx.sum (Nx.mul weights (Nx.matmul_segments ~init:i ids x w)))
          init));
  if not (Array.exists outside c.ids) then
    agrees "in biases gathered by id"
      (fun b -> loss (Nx.matmul_segments ~init:(Nx.take ~axis:0 ids b) ids x w))
      (made [| c.e; c.n |] 1.6)

let test_nesting () =
  let x = v [| 0.5; -1. |] in
  let cube y = Nx.sum (Nx.mul y (Nx.mul y y)) in
  equal ~msg:"second derivative" floats [| 3.; -6. |]
    (Nx.to_array (Rune.grad' (fun x -> Nx.sum (Rune.grad' cube x)) x));
  let minus_sin = Array.map (fun x -> -.Float.sin x) [| 0.5; -1. |] in
  let minus_cos = Array.map (fun x -> -.Float.cos x) [| 0.5; -1. |] in
  equal ~msg:"jvp of grad" floats minus_sin
    (Nx.to_array
       (snd
          (Rune.jvp'
             (Rune.grad' (fun x -> Nx.sum (Nx.sin x)))
             x
             (v [| 1.; 1. |]))));
  equal ~msg:"grad of jvp" floats minus_cos
    (Nx.to_array
       (Rune.grad'
          (fun x -> Nx.sum (snd (Rune.jvp' Nx.cos x (Nx.ones_like x))))
          x));
  let one = v [| 1. |] in
  equal ~msg:"perturbations apart" floats [| 1. |]
    (Nx.to_array
       (Rune.grad'
          (fun x ->
            Nx.sum (Nx.mul x (Rune.grad' (fun y -> Nx.sum (Nx.add x y)) one)))
          one))

let test_read () =
  let f x = if Nx.item [ 0 ] x > 0. then Nx.sum (Nx.sin x) else Nx.sum x in
  equal floats [| Float.cos 1. |] (Nx.to_array (Rune.grad' f (v [| 1. |])))

let test_detach () =
  equal floats [| 2.; -1. |]
    (Nx.to_array
       (Rune.grad'
          (fun x -> Nx.sum (Nx.mul x (Rune.detach x)))
          (v [| 2.; -1. |])))

(* An addition under reverse mode adds its primal, once. *)
let test_total () =
  let total = Rune.Total.make () in
  let _, sum =
    Rune.Total.collect total ~init:(v [| 0. |]) (fun () ->
        Rune.grad'
          (fun x ->
            Rune.Total.add total x;
            Nx.sum (Nx.sin x))
          (v [| 2. |]))
  in
  equal floats [| 2. |] (Nx.to_array sum)

(* A gradient lies where its parameter does, a placed creation's included,
   whatever the values it meets. A place's cotangent moves back to its
   operand. *)
let test_placement () =
  let where x = Format.asprintf "%a" Nx.Placement.pp (Nx.placement x) in
  let x = Nx.place Count.on (v [| 1.; 2. |]) in
  let g = Rune.grad' (fun x -> Nx.sum (Nx.sin x)) x in
  equal ~msg:"placed" string (where x) (where g);
  let w = Nx.place Count.on (v [| 3.; 4. |]) in
  let z = Nx.zeros_at Count.on f64 [| 2 |] in
  let g = Rune.grad' (fun x -> Nx.sum (Nx.mul x w)) z in
  equal ~msg:"a creation's" string (where z) (where g);
  equal ~msg:"its values" floats [| 3.; 4. |]
    (Nx.to_array (Nx.place Nx.Host.on g));
  let module Two = Operand.Two in
  let x = Nx.place Two.on (v [| 1.; 2. |]) in
  let w = Nx.place (Two.split ~axis:0) (v [| 3.; 4. |]) in
  let g = Rune.grad' (fun x -> Nx.sum (Nx.mul x w)) x in
  equal ~msg:"beside a cut" string (where x) (where g);
  let h = v [| 1.; 2. |] in
  let there x = Nx.sin (Nx.place Count.on x) in
  let g = Rune.grad' (fun x -> Nx.sum (Nx.place Nx.Host.on (there x))) h in
  equal ~msg:"a place's cotangent" string (where h) (where g)

(* A take of positions split over two devices, from a value whole on both or
   split along the taken axis, has the gradient it has on one device, where
   the value lies. Beside a value whole on both, each device scatters its
   half of the cotangent, and a position both hold sums the halves; beside
   a value split so, the positions move to each half of the gradient. *)
let test_cut_take () =
  let module Two = Operand.Two in
  let where x = Format.asprintf "%a" Nx.Placement.pp (Nx.placement x) in
  let h = Nx.create f64 [| 4; 2 |] [| 1.; 2.; 3.; 4.; 5.; 6.; 7.; 8. |] in
  let ph = Nx.create Nx.int64 [| 4 |] [| 3L; 0L; 3L; 1L |] in
  let f p x = Nx.sum (Nx.square (Nx.take ~axis:0 p x)) in
  let expected = Nx.to_array (Rune.grad' (f ph) h) in
  let split = Two.split ~axis:0 in
  let check msg q =
    let x = Nx.place q h in
    let g = Rune.grad' (f (Nx.place split ph)) x in
    equal ~msg string (where x) (where g);
    equal ~msg floats expected (Nx.to_array (Nx.place Nx.Host.on g))
  in
  check "whole" Two.on;
  check "split" split

(* Placement

   Every tangent and cotangent lies at its primal's placement, so a forward pass
   nx routes has a backward pass it routes: a gradient lies where its parameter
   does and holds the values it holds on one device. *)

module Two = Operand.Two

let where_of x = Format.asprintf "%a" Nx.Placement.pp (Nx.placement x)
let near = array (float_rel ~rel:1e-12 ~abs:1e-12)

(* [numel s] elements from [seed]. *)
let fill seed s =
  Array.init (numel s) (fun k -> Float.sin ((Float.of_int k *. 1.7) +. seed))

let at p ?(seed = 0.) s = Nx.place p (Nx.create f64 s (fill seed s))

type 'd f64_at = (float, D.float64_elt, 'd) Nx.t

(* A function of a parameter and of constants, at any set. *)
type fn = { f : 'd. 'd f64_at array -> 'd f64_at -> 'd f64_at }

(* [f]'s gradient at [x] beside [consts] lies at [x]'s placement and equals the
   gradient on the host. *)
let placed_grad ~msg { f } consts x =
  let g = Rune.grad' (f consts) x in
  equal ~msg string (where_of x) (where_of g);
  let host y = Nx.place Nx.Host.on y in
  let expected = Rune.grad' (f (Array.map host consts)) (host x) in
  equal ~msg near (Nx.to_array expected) (Nx.to_array (host g))

(* A reduction's cotangent, cut along axis 0 by [w], broadcast back over the
   axis it summed meets [c], cut along axis 1. *)
let rows =
  {
    f = (fun k y -> Nx.sum (Nx.mul (Nx.sum ~axes:[ 1 ] (Nx.mul y k.(0))) k.(1)));
  }

let test_cut_residual () =
  placed_grad ~msg:"rows" rows
    [| at (Two.split ~axis:1) [| 4; 6 |]; at (Two.split ~axis:0) [| 4 |] |]
    (at Two.on ~seed:1. [| 4; 6 |])

(* Two contributions, cut along different axes. *)
let cuts =
  {
    f = (fun k x -> Nx.add (Nx.sum (Nx.mul x k.(0))) (Nx.sum (Nx.mul x k.(1))));
  }

let test_two_cuts () =
  placed_grad ~msg:"a sum" cuts
    [|
      at (Two.split ~axis:0) [| 4; 4 |];
      at (Two.split ~axis:1) ~seed:2. [| 4; 4 |];
    |]
    (at Two.on ~seed:1. [| 4; 4 |])

(* A chain of movements whose transposes cannot regroup a cut. *)
let chain r c =
  {
    f =
      (fun k x ->
        Nx.sum (Nx.mul (Nx.transpose (Nx.reshape [| r; c |] x)) k.(0)));
  }

let test_movements () =
  let check msg r c =
    placed_grad ~msg (chain r c)
      [| at (Two.split ~axis:0) [| c; r |] |]
      (at Two.on ~seed:1. [| r * c |])
  in
  check "a reshape and a transpose, uneven" 2 3;
  check "a reshape and a transpose, even" 2 4;
  placed_grad ~msg:"a slice"
    { f = (fun k x -> Nx.sum (Nx.mul (Nx.slice [ R (1, 4) ] x) k.(0))) }
    [| at (Two.split ~axis:0) [| 3; 2 |] |]
    (at Two.on ~seed:1. [| 5; 2 |])

(* The lines of [f]'s gradient program at [x] that place a cut value elsewhere:
   a gather. A place that reads a whole value, which each device views, is
   none. *)
let gathers f x =
  let on = Format.asprintf "%a" Nx.Placement.pp Two.on in
  let program = Rune.program T.tensor T.tensor (Rune.grad' f) x in
  let lines =
    String.split_on_char '\n' (Format.asprintf "%a" Rune.pp_program program)
  in
  let whole = " at " ^ on ^ ")" in
  let gather l =
    match String.split_first ~sep:"= Place (" l with
    | None -> false
    | Some (_, operand) -> not (String.includes ~affix:whole operand)
  in
  List.filter gather lines

(* Data-parallel gradients: the parameters whole, the batch cut. A bias's or a
   mean's cotangent sums over the cut batch by partials, and the gradient lies
   whole without gathering an activation. *)
let test_data_parallel () =
  let x = at (Two.split ~axis:0) [| 8; 6 |] in
  let w1 = at Two.on ~seed:1. [| 6; 5 |] and b1 = at Two.on ~seed:2. [| 5 |] in
  let w2 = at Two.on ~seed:3. [| 5; 3 |] in
  let mlp (w1, (b1, w2)) =
    let y = Nx.matmul (Nx.tanh (Nx.add (Nx.matmul x w1) b1)) w2 in
    Nx.mean (Nx.mul y y)
  in
  let p = T.(pair tensor (pair tensor tensor)) in
  let g1, (gb, g2) = Rune.grad p mlp (w1, (b1, w2)) in
  let on = Format.asprintf "%a" Nx.Placement.pp Two.on in
  equal ~msg:"placements" (list string) [ on; on; on ]
    (List.map where_of [ g1; gb; g2 ]);
  let flat (w1, (b1, w2)) =
    Nx.concatenate ~axis:0 [ Nx.flatten w1; b1; Nx.flatten w2 ]
  in
  let split v =
    let w1 = Nx.reshape [| 6; 5 |] (Nx.slice [ R (0, 30) ] v) in
    let b1 = Nx.slice [ R (30, 35) ] v in
    (w1, (b1, Nx.reshape [| 5; 3 |] (Nx.slice [ R (35, 50) ] v)))
  in
  let check msg f b = equal ~msg (list string) [] (gathers f b) in
  check "an MLP" (fun v -> mlp (split v)) (flat (w1, (b1, w2)));
  let mu = at Two.on ~seed:4. [| 6 |] in
  check "a mean subtracted" (fun mu -> Nx.sum (Nx.square (Nx.sub x mu))) mu;
  check "a bias added" (fun b -> Nx.sum (Nx.mul (Nx.add x b) x)) mu;
  check "a broadcast read twice"
    (fun b ->
      let bb = Nx.broadcast_to [| 8; 6 |] b in
      Nx.add (Nx.sum (Nx.mul bb x)) (Nx.sum (Nx.mul bb bb)))
    mu

(* A tangent or a cotangent given at another placement than its primal's raises,
   naming both. *)
let test_given_elsewhere () =
  let x = at Two.on [| 4 |] and cut = at (Two.split ~axis:0) ~seed:1. [| 4 |] in
  let on = where_of x and split = where_of cut in
  let given name ~primal ~given =
    Invalid_argument
      (Printf.sprintf "%s: the root: at %s in the %s, at %s in the %s" name on
         primal split given)
  in
  raises (given "Rune.jvp'" ~primal:"parameters" ~given:"tangents") (fun () ->
      Rune.jvp' Nx.sin x cut);
  let _, back = Rune.vjp' Nx.sin x in
  raises (given "Rune.vjp'" ~primal:"result" ~given:"cotangents") (fun () ->
      back cut);
  let _, apply = Rune.linearize T.tensor T.tensor Nx.sin x in
  raises (given "Rune.linearize" ~primal:"parameters" ~given:"tangents")
    (fun () -> apply cut);
  let transpose =
    Rune.linear_transpose T.tensor T.tensor (fun x -> Nx.mul_s x 2.) x
  in
  raises (given "Rune.linear_transpose" ~primal:"result" ~given:"cotangents")
    (fun () -> transpose cut);
  let elsewhere x = Nx.place (Two.split ~axis:0) x in
  let f = Rune.custom_jvp T.tensor T.tensor (fun x -> (Nx.sin x, elsewhere)) in
  raises
    (Invalid_argument
       (Printf.sprintf
          "Rune.custom_jvp: the root: at %s in the tangent map's result, at %s \
           in the result"
          split on))
    (fun () -> Rune.jvp' f x x);
  let g = Rune.custom_vjp T.tensor T.tensor (fun x -> (Nx.sin x, elsewhere)) in
  raises
    (Invalid_argument
       (Printf.sprintf
          "Rune.custom_vjp: the root: at %s in the pullback's result, at %s in \
           the arguments"
          split on))
    (fun () -> Rune.grad' (fun x -> Nx.sum (g x)) x)

(* A Jacobian of a cut argument, whose basis lies at the argument's or the
   result's placement, holds the values it holds on the host. *)
let test_jacobians () =
  let x = at (Two.split ~axis:0) [| 4 |] in
  let host = Nx.place Nx.Host.on x in
  let check msg expected j =
    equal ~msg near (Nx.to_array expected) (Nx.to_array (Nx.place Nx.Host.on j))
  in
  check "jacfwd'" (Rune.jacfwd' Nx.sin host) (Rune.jacfwd' Nx.sin x);
  check "jacrev'" (Rune.jacrev' Nx.sin host) (Rune.jacrev' Nx.sin x)

(* The law: wherever nx routes [f]'s forward pass, over parameters and constants
   each whole or cut along an axis, its gradient lies at the parameter's
   placement, equals the gradient on the host, and agrees with finite
   differences. *)

type case = {
  name : string;
  fn : fn;
  shapes : int -> int -> int array * int array list;
      (** The parameter's shape and the constants', from [m] and [n]. *)
}

let law_cases =
  let open Nx in
  [
    {
      name = "x * a";
      fn = { f = (fun k x -> sum (mul x k.(0))) };
      shapes = (fun m n -> ([| m; n |], [ [| m; n |] ]));
    };
    {
      name = "a reduction's cotangent meets a cut";
      fn = rows;
      shapes = (fun m n -> ([| m; n |], [ [| m; n |]; [| m |] ]));
    };
    {
      name = "two contributions";
      fn = cuts;
      shapes = (fun m n -> ([| m; n |], [ [| m; n |]; [| m; n |] ]));
    };
    {
      name = "a reshape and a transpose";
      fn =
        {
          f =
            (fun k x ->
              let s = shape x in
              sum (mul (transpose (reshape [| s.(1); s.(0) |] x)) k.(0)));
        };
      shapes = (fun m n -> ([| m; n |], [ [| m; n |] ]));
    };
    {
      name = "a slice";
      fn =
        { f = (fun k x -> sum (mul (slice [ R (1, (shape x).(0)) ] x) k.(0))) };
      shapes = (fun m n -> ([| m + 1; n |], [ [| m; n |] ]));
    };
    {
      name = "a bias";
      fn = { f = (fun k x -> sum (mul (add k.(0) x) k.(0))) };
      shapes = (fun m n -> ([| n |], [ [| m; n |] ]));
    };
    {
      name = "exp of a broadcast";
      fn =
        {
          f = (fun k x -> sum (mul (exp (broadcast_to (shape k.(0)) x)) k.(0)));
        };
      shapes = (fun m n -> ([| n |], [ [| m; n |] ]));
    };
    {
      name = "a contraction";
      fn = { f = (fun k x -> sum (square (matmul x k.(0)))) };
      shapes = (fun _ n -> ([| 3; n |], [ [| n; 2 |] ]));
    };
  ]

(* Where an array lies: whole on both devices, or cut along an axis it has. *)
let placement_of s k =
  if k = 0 || Array.length s = 0 then Two.on
  else Two.split ~axis:(min (k - 1) (Array.length s - 1))

(* A case, [m] and [n], and where the parameter then each constant lies: [0]
   whole, [k] cut along axis [k - 1]. *)
let law_gen =
  let open Gen in
  let pp ppf (c, m, n, ks, _) =
    Format.fprintf ppf "%s, m %d, n %d, at %a" c.name m n
      Format.(pp_print_list ~pp_sep:pp_print_space pp_print_int)
      ks
  in
  with_pp pp
    (let+ c = of_list law_cases
     and+ m = of_list [ 0; 1; 2; 3; 5 ]
     and+ n = of_list [ 1; 2; 3 ]
     and+ ks = list ~size:(constant 3) (int_range 0 2)
     and+ seed = int_range 0 99 in
     (c, m, n, ks, float_of_int seed))

let law_placed (c, m, n, ks, seed) =
  let xs, cs = c.shapes m n in
  let ks = Array.of_list ks in
  let x = at (placement_of xs ks.(0)) ~seed xs in
  let consts =
    Array.of_list
      (List.mapi
         (fun j s ->
           at (placement_of s ks.(j + 1)) ~seed:(seed +. 1. +. float_of_int j) s)
         cs)
  in
  (* A forward pass nx refuses has no backward pass to check. *)
  (match c.fn.f consts x with
  | exception Invalid_argument _ -> reject ()
  | _ -> ());
  let cut y = not (Nx.Placement.equal (Nx.placement y) Two.on) in
  cover c.name true;
  cover "a whole parameter beside a cut"
    ((not (cut x)) && Array.exists cut consts);
  cover "a cut parameter" (cut x);
  cover "uneven windows" (m = 5 && (cut x || Array.exists cut consts));
  cover "an empty window" (m = 1 && (cut x || Array.exists cut consts));
  cover "no element" (Nx.numel x = 0);
  placed_grad ~msg:"gradient" c.fn consts x;
  if Nx.numel x > 0 then
    equal ~msg:"finite differences" (result unit string) (Ok ())
      (Rune.check_grads T.tensor (c.fn.f consts) x)

let test_jacrev () =
  let a = Nx.create f64 [| 2; 3 |] [| 1.; 2.; 3.; 4.; 5.; 6. |] in
  let x = v [| 1.; 2.; -3. |] in
  let j = Rune.jacrev' (fun x -> Nx.matmul a x) x in
  equal ~msg:"a matrix's shape" (array int) [| 2; 3 |] (Nx.shape j);
  equal ~msg:"a matrix" floats (Nx.to_array a) (Nx.to_array j);
  let f x = Nx.mul x (Nx.sin x) in
  equal ~msg:"against jacfwd'" floats
    (Nx.to_array (Rune.jacfwd' f x))
    (Nx.to_array (Rune.jacrev' f x));
  let z =
    Nx.create c128 [| 2 |] [| { re = 1.; im = 2. }; { re = -1.; im = 0.5 } |]
  in
  equal ~msg:"complex-differentiable" close_pairs
    (pairs (Rune.jacfwd' (fun z -> Nx.mul z z) z))
    (pairs (Rune.jacrev' (fun z -> Nx.mul z z) z));
  equal ~msg:"no element" (array int) [| 0; 3 |]
    (Nx.shape (Rune.jacrev' (fun x -> Nx.slice [ R (0, 0) ] x) x))

let test_check_grads () =
  equal ~msg:"agrees" (result unit string) (Ok ())
    (Rune.check_grads T.tensor (fun x -> Nx.sum (Nx.sin x)) (v [| 0.3; 1. |]));
  (* A jump: the differences of step 1e-4 see a slope of -4999, the gradient one
     of 1. *)
  let jump x = Nx.sum (Nx.where (Nx.greater_s x 0.) x (Nx.add_s x 1.)) in
  equal ~msg:"a jump" (result unit string)
    (Error
       "Rune.check_grads: the directional derivative along ones is -4999, and \
        the gradient predicts 1")
    (Rune.check_grads T.tensor jump (v [| 0. |]));
  (* A slope of -1e6 prints as the shortest decimal that reads back, the same
     on every system: the C library's [%g] wrote 1e+06, 1e+006 under
     mingw-w64. *)
  let cliff x =
    Nx.sum (Nx.where (Nx.greater_s x 0.) x (Nx.add_s x (1e6 +. 1.)))
  in
  equal ~msg:"a cliff" (result unit string)
    (Error
       "Rune.check_grads: the directional derivative along ones is -1000000, \
        and the gradient predicts 1")
    (Rune.check_grads ~eps:0.5 T.tensor cliff (v [| 0. |]))

(* Convolutions *)

(* A convolution, or its transpose, over the spatial axes of [d], the extents of
   the convolution's input: [taps] the kernel's extents, [groups] groups of [cg]
   input and [og] output channels. *)
type conv_case = {
  transpose : bool;
  n : int;
  d : int array;
  taps : int array;
  stride : int array;
  padding : (int * int) array;
  dilation : int array;
  groups : int;
  cg : int;
  og : int;
  seed : float;
}

let pp_ints ppf a =
  Format.fprintf ppf "[%s]"
    (String.concat ";" (Array.to_list (Array.map string_of_int a)))

let pp_conv ppf c =
  let pad (lo, hi) = Printf.sprintf "(%d,%d)" lo hi in
  Format.fprintf ppf
    "%s n %d, d %a, taps %a, stride %a, padding [%s], dilation %a, %d groups \
     of %d in and %d out, seed %g"
    (if c.transpose then "conv_transpose" else "conv")
    c.n pp_ints c.d pp_ints c.taps pp_ints c.stride
    (String.concat ";" (Array.to_list (Array.map pad c.padding)))
    pp_ints c.dilation c.groups c.cg c.og c.seed

let conv_gen =
  let open Gen in
  let axes k g = array ~size:(constant k) g in
  (let* k = int_range 1 2 in
   let+ transpose = bool
   and+ n = of_list [ 0; 1; 1; 2 ]
   and+ d = axes k (int_range 0 4)
   and+ taps = axes k (of_list [ 0; 1; 2; 2; 3 ])
   and+ stride = axes k (int_range 1 3)
   and+ padding = axes k (pair (int_range (-1) 2) (int_range (-1) 2))
   and+ dilation = axes k (int_range 1 2)
   and+ groups = int_range 1 2
   and+ cg = int_range 1 2
   and+ og = int_range 1 4
   and+ seed = float_range 0. 6. in
   { transpose; n; d; taps; stride; padding; dilation; groups; cg; og; seed })
  |> with_pp pp_conv

(* Inputs padded to none of their elements: one window of [x] at stride 2,
   which the padding cuts out, and a batch of no image. *)
let conv_examples =
  [
    {
      transpose = false;
      n = 0;
      d = [| 0 |];
      taps = [| 1 |];
      stride = [| 1 |];
      padding = [| (1, 0) |];
      dilation = [| 1 |];
      groups = 1;
      cg = 2;
      og = 1;
      seed = 0.;
    };
    {
      transpose = true;
      n = 1;
      d = [| 0 |];
      taps = [| 1 |];
      stride = [| 2 |];
      padding = [| (1, 1) |];
      dilation = [| 1 |];
      groups = 1;
      cg = 2;
      og = 2;
      seed = 0.;
    };
  ]

let conv_of c x w =
  let op = if c.transpose then Nx.conv_transpose else Nx.conv in
  op ~stride:c.stride ~padding:c.padding ~dilation:c.dilation ~groups:c.groups x
    w

let filled seed s = Nx.create f64 s (spread seed (Array.fold_left ( * ) 1 s))

(* The operands of [c]: a transpose's [x] has the shape of the convolution of an
   input of extents [d]. *)
let conv_operands c =
  let w =
    filled (c.seed +. 1.)
      (Array.concat [ [| c.groups * c.og |]; c.taps; [| c.cg |] ])
  in
  let z =
    Nx.zeros f64 (Array.concat [ [| c.n |]; c.d; [| c.groups * c.cg |] ])
  in
  let x = if c.transpose then conv_of { c with transpose = false } z w else z in
  (filled c.seed (Nx.shape x), w)

(* The pullbacks of [<c̄, f (x, w)>] in [x] and in [w] together, each paired with
   a direction, against the central difference along it, which is exact but for
   rounding: a convolution is linear in each operand. *)
let conv_law pullback c =
  let x, w = conv_operands c in
  cover "a transpose" c.transpose;
  cover "groups" (c.groups > 1);
  cover "one channel in and out a group" (c.cg = 1 && c.og = 1);
  cover "three channels out or more" (c.groups * c.og >= 3);
  cover "a stride past 1" (Array.exists (fun s -> s > 1) c.stride);
  cover "a cutting padding"
    (Array.exists (fun (lo, hi) -> lo < 0 || hi < 0) c.padding);
  cover "two spatial axes" (Array.length c.d = 2);
  cover "a kernel of no tap" (Array.mem 0 c.taps);
  cover "a dilation past 1" (Array.exists (fun d -> d > 1) c.dilation);
  (* A contraction of windows over a padding of [x] that keeps none of its
     elements. *)
  let pads = Array.exists (fun p -> p <> (0, 0)) c.padding in
  let none =
    c.n = 0
    || Array.exists2
         (fun d (lo, hi) -> d + Int.min lo 0 + Int.min hi 0 <= 0)
         c.d c.padding
  in
  cover "a conv's padding that keeps no element"
    ((not c.transpose) && pads && none
    && (not (Array.mem 0 c.taps))
    && not (c.cg = 1 && c.og = 1));
  let y = conv_of c x w in
  cover "a zero-size result" (Nx.numel y = 0);
  let ct = filled (c.seed +. 2.) (Nx.shape y) in
  let gx, gw = pullback c x w ct in
  equal ~msg:"x's cotangent shape" (array int) (Nx.shape x) (Nx.shape gx);
  equal ~msg:"w's cotangent shape" (array int) (Nx.shape w) (Nx.shape gw);
  let loss x w = Nx.item [] (Nx.sum (Nx.mul ct (conv_of c x w))) in
  let mass a = sum_abs (Nx.to_array a) in
  let size a b = mass ct *. a *. b in
  let u = filled (c.seed +. 3.) (Nx.shape x) in
  let fd = (loss (Nx.add x u) w -. loss (Nx.sub x u) w) /. 2. in
  adjoint ~msg:"x's pullback"
    ~size:(size (mass x +. mass u) (mass w))
    [| fd |]
    (Nx.to_array (Nx.mul gx u));
  let u = filled (c.seed +. 4.) (Nx.shape w) in
  let fd = (loss x (Nx.add w u) -. loss x (Nx.sub w u)) /. 2. in
  adjoint ~msg:"w's pullback"
    ~size:(size (mass x) (mass w +. mass u))
    [| fd |]
    (Nx.to_array (Nx.mul gw u))

let eager_pullback c x w ct =
  let _, pb = Rune.vjp (two ()) T.tensor (fun (x, w) -> conv_of c x w) (x, w) in
  pb ct

(* Compiled, the cases draw one of a few convolutions, each compiled once: the
   examples, then convolutions that reach every other case the law covers. *)
let conv_programs =
  let c transpose n d taps stride padding dilation groups cg og =
    {
      transpose;
      n;
      d;
      taps;
      stride;
      padding;
      dilation;
      groups;
      cg;
      og;
      seed = 0.;
    }
  in
  Array.of_list
    (conv_examples
    @ [
        c false 2 [| 4; 3 |] [| 2; 2 |] [| 1; 2 |]
          [| (0, -1); (1, 0) |]
          [| 2; 1 |] 2 1 2;
        c false 1 [| 3 |] [| 0 |] [| 1 |] [| (0, 0) |] [| 1 |] 1 1 1;
        c true 1 [| 4 |] [| 3 |] [| 3 |] [| (1, 2) |] [| 2 |] 2 2 1;
        c false 1 [| 2; 2 |] [| 1; 3 |] [| 2; 1 |]
          [| (-1, 0); (2, 2) |]
          [| 1; 1 |] 1 2 3;
      ])

let conv_compiled =
  Array.map
    (fun c ->
      lazy
        (Rune.jit
           T.(tensor @-> tensor @-> tensor @-> returns (pair tensor tensor))
           (eager_pullback c)))
    conv_programs

(* A program and the seed of its operands. *)
let conv_drawn =
  let open Gen in
  let pp ppf (i, seed) = pp_conv ppf { (conv_programs.(i)) with seed } in
  with_pp pp
    (let+ i = int_range 0 (Array.length conv_programs - 1)
     and+ seed = float_range 0. 6. in
     (i, seed))

let conv_drawn_examples =
  List.init (Array.length conv_programs) (fun i -> (i, 0.))

let conv_jit (i, seed) =
  Compiled.here ();
  let pull _ x w ct = Lazy.force conv_compiled.(i) x w ct in
  conv_law pull { (conv_programs.(i)) with seed }

(* conv_transpose at stride 2 of three channels into one: its pullbacks in both
   operands, eagerly and compiled, at values whose sums are exact. The compiled
   pullback in [w] computes [x]'s channels as the lanes of one vector of
   float64, and reads [x] spread, a zero between its elements, which it selects
   lane by lane at float64's width. *)
let test_spread_channels () =
  Compiled.here ();
  let f (x, w) = Nx.conv_transpose ~stride:[| 2 |] x w in
  let pullback x w ct = snd (Rune.vjp (two ()) T.tensor f (x, w)) ct in
  let x = Nx.create f64 [| 1; 2; 3 |] [| 1.; 2.; 3.; 4.; 5.; 6. |] in
  let w = Nx.create f64 [| 3; 1; 1 |] [| 1.; 2.; 3. |] in
  let ct = Nx.create f64 [| 1; 3; 1 |] [| 1.; 2.; 3. |] in
  let check how (gx, gw) =
    equal ~msg:(how ^ ": x's cotangent") (array float_exact)
      [| 1.; 2.; 3.; 3.; 6.; 9. |] (Nx.to_array gx);
    equal ~msg:(how ^ ": w's cotangent") (array float_exact)
      [| 13.; 17.; 21. |] (Nx.to_array gw)
  in
  check "eager" (pullback x w ct);
  check "compiled"
    (Rune.jit
       T.(tensor @-> tensor @-> tensor @-> returns (pair tensor tensor))
       pullback x w ct)

(* Scans of a constant

   The running sum, product, maximum or minimum along [x] of the constant 2,
   continued from the carry [c]: the program reads none of its load, so [y]
   varies with [c] alone. [dc] is [∂y_i / ∂c]: for [x] of 3 elements, 1 for a
   sum, [2^(i + 1)] for a product, and for an extreme 1 where [c] beats 2 and 0
   where 2 beats [c]. Where not [loaded], the scan has no load, and where
   [half], it scans float16 from a float32 carry, its carrier. *)

type constant_scan = {
  name : string;
  monoid : Nx_kernel.monoid;
  loaded : bool;
  half : bool;
  c : float;
  dc : float array;
}

let constant_scans =
  let ones = [| 1.; 1.; 1. |] and zeros = [| 0.; 0.; 0. |] in
  let case ?(loaded = true) ?(half = false) name monoid c dc =
    { name; monoid; loaded; half; c; dc }
  in
  [
    case "a sum" Sum 3. ones;
    case "a product" Prod 3. [| 2.; 4.; 8. |];
    case "a maximum at the carry" Max 3. ones;
    case "a maximum at the elements" Max 1. zeros;
    case "a minimum at the carry" Min 1. ones;
    case "a minimum at the elements" Min 3. zeros;
    case "a float16 product" ~half:true Prod 3. [| 2.; 4.; 8. |];
    case "a sum of no load" ~loaded:false Sum 3. ones;
    case "a product of no load" ~loaded:false Prod 3. [| 2.; 4.; 8. |];
    case "a maximum of no load" ~loaded:false Max 3. ones;
  ]

let scan_in (type s r) (dt : (float, s) D.t) (wide : (float, r) D.t) s (x, c) =
  let x = Nx.cast dt x and c = Nx.cast wide c in
  let ins = Iarray.of_list (if s.loaded then [ D.Any dt ] else []) in
  let prog = P.of_exprs ~ins [| P.E.any (P.E.const dt 2.) |] in
  Nx.cast f64
    (Nx.Prim.eval ~by:"test"
       (Scan
          {
            layout = contiguous (Nx.shape x);
            axis = 0;
            prog;
            reduction = Monoid (s.monoid, 0, dt);
            loads = (if s.loaded then [| Plain x |] else [||]);
            carry = Some (Any c);
            at = (if s.loaded then None else Some (Nx.placement c));
          }))

let constant_scan s =
  if s.half then scan_in Nx.float16 Nx.float32 s else scan_in f64 f64 s

(* The tangent along [(1, 1)] is [dc], and the pullback of [w] is [(0, Σ w_i
   dc_i)], eager and compiled. *)
let test_constant_scan s =
  Compiled.here ();
  let f = constant_scan s in
  let x = v [| 5.; 6.; 7. |] and c = v [| s.c |] in
  let w = v [| 1.; 10.; 100. |] in
  let jvp x c =
    snd (Rune.jvp (two ()) T.tensor f (x, c) (Nx.ones_like x, Nx.ones_like c))
  in
  let vjp x c w = snd (Rune.vjp (two ()) T.tensor f (x, c)) w in
  let jit_jvp = Rune.jit T.(tensor @-> tensor @-> returns tensor) jvp
  and jit_vjp =
    Rune.jit
      T.(tensor @-> tensor @-> tensor @-> returns (pair tensor tensor))
      vjp
  in
  let gc = [| Nx.item [] (Nx.sum (Nx.mul w (v s.dc))) |] in
  let pullback what (gx, gc') =
    equal ~msg:(what ^ " in x") (array float_exact) [| 0.; 0.; 0. |]
      (Nx.to_array gx);
    equal ~msg:(what ^ " in c") (array float_exact) gc (Nx.to_array gc')
  in
  equal ~msg:"tangent" (array float_exact) s.dc (Nx.to_array (jvp x c));
  equal ~msg:"compiled tangent" (array float_exact) s.dc
    (Nx.to_array (jit_jvp x c));
  pullback "pullback" (vjp x c w);
  pullback "compiled pullback" (jit_vjp x c w)

(* Errors *)

type message = Is of string | Starts of string

(* A float array of any width, so that a cotangent's dtype may differ from its
   result's. *)
type real = Real : (float, 's, Nx.host) Nx.t -> real

let real = T.v (fun c (Real x) -> Real (T.Walk.tensor c x))
let tall = Nx.create f64 [| 3; 2 |] [| 1.; 0.; 0.; 1.; 0.5; 0.5 |]

let errors =
  let vector = v [| 1.; 2. |] and ints = Nx.zeros Nx.int32 [| 2 |] in
  let pull f =
    ignore (snd (Rune.vjp T.tensor (two ()) (fun x -> (x, x)) vector) f)
  in
  [
    ( "grad of a vector",
      Is "Rune.grad: the objective must return a real scalar, got float64 [2]",
      fun () -> ignore (Rune.grad T.tensor Fun.id vector) );
    ( "grad' of a complex scalar",
      Is
        "Rune.grad': the objective must return a real scalar, got complex128 \
         [1]",
      fun () -> ignore (Rune.grad' Fun.id (z 1. 0.)) );
    ( "grad' of integer parameters",
      Is "Rune.grad': the parameters hold no real or complex tensor",
      fun () -> ignore (Rune.grad' (fun x -> Nx.sum (Nx.cast f64 x)) ints) );
    ( "value_and_grad of a vector",
      Is
        "Rune.value_and_grad: the objective must return a real scalar, got \
         float64 [2]",
      fun () -> ignore (Rune.value_and_grad T.tensor Fun.id vector) );
    ( "value_and_grad' of a vector",
      Is
        "Rune.value_and_grad': the objective must return a real scalar, got \
         float64 [2]",
      fun () -> ignore (Rune.value_and_grad' Fun.id vector) );
    ( "value_and_grad_aux of a vector",
      Is
        "Rune.value_and_grad_aux: the objective must return a real scalar, got \
         float64 [2]",
      fun () ->
        ignore
          (Rune.value_and_grad_aux T.tensor T.tensor (fun x -> (x, x)) vector)
    );
    ( "vjp of integer parameters",
      Is "Rune.vjp: the parameters hold no real or complex tensor",
      fun () -> ignore (Rune.vjp T.tensor T.tensor (Nx.cast f64) ints) );
    ( "a cotangent of another shape",
      Is "Rune.vjp: 1: shape [2] in the result, [3] in the cotangents",
      fun () -> pull (vector, v [| 1.; 1.; 1. |]) );
    ( "a cotangent of another dtype",
      Is "Rune.vjp: the root: float64 in the result, float32 in the cotangents",
      fun () ->
        let _, pullback = Rune.vjp T.tensor real (fun x -> Real x) vector in
        ignore (pullback (Real (Nx.ones Nx.float32 [| 2 |]))) );
    ( "cotangents of other visits",
      Starts "Rune.vjp: ",
      fun () ->
        let _, pullback =
          Rune.vjp T.tensor T.(list tensor) (fun x -> [ x ]) vector
        in
        ignore (pullback [ vector; vector ]) );
    ( "jacrev' of a complex result",
      Is
        "Rune.jacrev': the result is complex and the argument real, so the \
         Jacobian has no place in the argument's dtype; use Rune.jacfwd'",
      fun () -> ignore (Rune.jacrev' (Nx.cast c128) vector) );
    ( "check_grads of a vector",
      Is
        "Rune.check_grads: the objective must return a real scalar, got \
         float64 [2]",
      fun () -> ignore (Rune.check_grads T.tensor Fun.id vector) );
    ( "a complete QR of a tall matrix",
      Is
        "Rune.grad': the tangent of a complete QR factorisation of a tall \
         matrix has no definition",
      fun () ->
        ignore
          (Rune.grad' (fun x -> Nx.sum (fst (Nx.qr ~factors:Complete x))) tall)
    );
    ( "a complete SVD of a non-square matrix",
      Is
        "Rune.grad': the tangent of a complete SVD of a non-square matrix has \
         no definition",
      fun () ->
        ignore
          (Rune.grad'
             (fun x ->
               let u, _, _ = Nx.svd ~factors:Complete f64 x in
               Nx.sum u)
             tall) );
  ]

let test_error (_, message, f) =
  match f () with
  | () -> failf "returned"
  | exception Invalid_argument m -> (
      match message with
      | Is e -> equal string e m
      | Starts p -> starts_with ~prefix:p m)

(* Two domains

   grad and jvp of one function, and one pullback that both domains apply, give
   on two domains what they give on one. *)

let product x = Nx.mul x (Nx.sin x)
let at = v [| 0.5; -1.; 2. |]
let direction k = v [| k; 1.; -2. |]

let domain_commands =
  let start () = snd (Rune.vjp' product at) in
  let pullback = abstract "pullback" in
  let pull p k = bits (p (direction k)) in
  let grad k =
    bits (Rune.grad' (fun x -> Nx.sum (Nx.mul (direction k) (product x))) at)
  in
  let jvp k = bits (snd (Rune.jvp' product at (direction k))) in
  let k = Gen.float_range (-2.) 2. in
  [
    command "start" (Gen.unit @-> makes pullback) start start;
    command "pull" (pullback ^-> k @-> returns bits_t) pull pull;
    command "grad" (k @-> returns bits_t) grad grad;
    command "jvp" (k @-> returns bits_t) jvp jvp;
  ]

(* grad of jit and jit of grad of exact functions give grad's bits

   A program is an expression of functions a compiled call computes exactly,
   whose derivatives sum no terms, over two operands of one dtype and shape,
   each in its view. Its compiled forms are made once and compile at the first
   case that draws the program; the cases draw a program and its operands'
   elements. Each program runs first as an example, so every run compiles each
   and covers the shapes and views it holds. *)

type jit_program =
  | Jit_program : {
      dt : (float, 's) Nx.dtype;
      shape : int array;
      xv : Operand.view;
      yv : Operand.view;
      e : Expr.t;
      g : ('s ft -> 's ft -> 's ft) Lazy.t;
      staged : ('s ft -> 's ft -> 's ft * 's ft) Lazy.t;
    }
      -> jit_program

let jit_program (type s) (dt : (float, s) Nx.dtype) shape xv yv e =
  let e = Expr.unsummed (Expr.exact e) in
  let f (x : s ft) (y : s ft) = Nx.sum (Expr.eval x y e) in
  let g = lazy (Rune.jit T.(tensor @-> tensor @-> returns tensor) f) in
  let staged =
    lazy
      (Rune.jit
         T.(tensor @-> tensor @-> returns (pair tensor tensor))
         (fun x y -> Rune.grad (two ()) (fun (x, y) -> f x y) (x, y)))
  in
  Jit_program { dt; shape; xv; yv; e; g; staged }

(* The expressions hold each constant {!Expr.gen} draws. *)
let jit_programs =
  let open Expr in
  let f32 = Nx.float32 in
  [
    jit_program f64 [||] Operand.Plain Operand.Plain
      (Bin (Mul, X, Un (Abs, Bin (Add, Y, K (Operand.F 0.)))));
    jit_program f32 [| 0; 3 |] Operand.Plain Operand.Flipped
      (Bin (Add, Un (Square, X), Y));
    jit_program f64 [| 1 |] (Operand.Offset 2) Operand.Plain
      (Bin
         ( Where_less,
           X,
           Bin (Maximum, Bin (Div, Y, K (Operand.F 2.)), K Operand.Least) ));
    jit_program f32 [| 2; 3 |] Operand.Strided Operand.Broadcast
      (Bin (Maximum, Un (Neg, X), Bin (Mul, Y, Bin (Mul, Y, K (Operand.F 0.5)))));
    jit_program f64 [| 3; 2 |] Operand.Permuted Operand.Plain
      (Bin
         ( Minimum,
           Bin (Mul, Un (Sqrt, Un (Abs, X)), Un (Recip, Bin (Add, X, Y))),
           Bin
             ( Minimum,
               Un (Flip 0, Bin (Sub, Y, Un (Square, X))),
               K (Operand.F Float.infinity) ) ));
    jit_program f32 [| 4 |] Operand.Flipped (Operand.Offset 1)
      (Bin (Div, X, Bin (Maximum, Y, K Operand.Greatest)));
    jit_program f64 [| 2; 2; 2 |] Operand.Broadcast Operand.Strided
      (Un (Flip 2, Bin (Sub, X, Un (Neg, Bin (Add, Y, K (Operand.F 1.))))));
    jit_program f32 [| 3; 1 |] Operand.Plain Operand.Permuted
      (Bin (Mul, Bin (Where_less, Y, X), Bin (Add, X, K (Operand.F (-0.)))));
    (* Past one kernel block. *)
    jit_program f64 [| 2; 300 |] Operand.Plain Operand.Plain
      (Bin (Mul, X, Bin (Minimum, X, Bin (Add, Y, K (Operand.F (-3.))))));
  ]

let pp_jit_case ppf (Jit_program p, x, y) =
  Format.fprintf ppf "%a %a, x %a, y %a: %a" Nx.pp_dtype p.dt Operand.pp_shape
    p.shape Operand.pp x Operand.pp y Expr.pp p.e

let jit_cases =
  let open Gen in
  (let* (Jit_program p as program) = of_list jit_programs in
   let+ x = Operand.draw_as p.xv p.shape
   and+ y = Operand.draw_as p.yv p.shape in
   (program, x, y))
  |> with_pp pp_jit_case

(* Each program at elements of the pool in turn. *)
let jit_examples =
  List.mapi
    (fun i (Jit_program p as program) ->
      ( program,
        Operand.of_pool p.xv p.shape i,
        Operand.of_pool p.yv p.shape (i + 7) ))
    jit_programs

let offset (v : Operand.view) = match v with Offset _ -> true | _ -> false

let law_jit (Jit_program p, xo, yo) =
  Compiled.here ();
  let s = p.shape in
  let x = Operand.make p.dt s xo and y = Operand.make p.dt s yo in
  cover "a zero-size shape" (numel s = 0);
  cover "one element" (numel s = 1);
  cover "a 0-d shape" (Array.length s = 0);
  cover "a view operand" (xo.view <> Plain || yo.view <> Plain);
  cover "an offset operand" (offset xo.view || offset yo.view);
  cover "a composition of over 6 functions" (Expr.size p.e > 6);
  let f x y = Nx.sum (Expr.eval x y p.e) in
  let pair (a, b) = (bits a, bits b) in
  let grad f =
    outcome (fun () -> pair (Rune.grad (two ()) (fun (x, y) -> f x y) (x, y)))
  in
  let expected = grad f in
  let t = outcome_t (Testable.pair bits_t bits_t) in
  equal ~msg:"grad of jit" t expected (grad (Lazy.force p.g));
  equal ~msg:"jit of grad" t expected
    (outcome (fun () -> pair (Lazy.force p.staged x y)))

(* Residuals *)

(* [x sin (x) exp (sin x)], one map of several nodes. *)
let fused x =
  let f = D.Any D.Float32 in
  let prog =
    P.v ~ins:[| f |]
      [|
        In 0;
        Op1 (Unary Sin, f, 0);
        Op1 (Unary Exp, f, 1);
        Op2 (Binary Mul, 0, 1);
        Op2 (Binary Mul, 3, 2);
      |]
      ~outs:[| 4 |]
  in
  fst
    (Nx.Prim.eval ~by:"test"
       (Map
          {
            layout = L.contiguous (Iarray.of_list [ Nx.numel x ]);
            prog;
            outs = [ Nx.float32 ];
            loads = [| Plain x |];
            at = None;
          }))

let test_residuals () =
  let n = 4096 in
  let x = Nx.place Memory.On.on (Nx.ones Nx.float32 [| n |]) in
  let keep f () = Rune.vjp' f x in
  (* The result's bytes alone: the map keeps its operand, [x]. *)
  equal ~msg:"one map" int (4 * n) (Memory.held (keep fused));
  (* Three maps keep their operands, the two intermediates among them. *)
  equal ~msg:"three maps" int
    (3 * 4 * n)
    (Memory.held (keep (fun x -> Nx.mul (Nx.sin x) (Nx.exp x))));
  ignore (Sys.opaque_identity x)

(* Casts

   A cast between float dtypes casts its tangent to the result's dtype and its
   cotangent back to its operand's, each as [Nx.cast] rounds: forward mode's
   tangent of a cast is the cast of the tangent, alone and into [f], and the
   gradient of [f] after a cast is the cast of [f]'s gradient at the cast
   parameter. Each case holds for every pair of float dtypes, float32 at
   bfloat16 among them. [f] is [Σ v sin v], computed by a map and a sum, or as
   one product of a row and a column. *)
type float_dtype = Float_dtype : (float, 's) Nx.dtype -> float_dtype

let float_dtypes =
  [
    Float_dtype Nx.float64;
    Float_dtype Nx.float32;
    Float_dtype Nx.float16;
    Float_dtype Nx.bfloat16;
    Float_dtype Nx.float8_e4m3fn;
    Float_dtype Nx.float8_e5m2;
    Float_dtype Nx.float4_e2m1fn;
  ]

let cast_gen =
  let open Gen in
  (let* s = Operand.shape in
   let+ o = Operand.draw s and+ d = Operand.draw s and+ product = bool in
   (product, s, o, d))
  |> with_pp (fun ppf (product, s, (o : Operand.t), (d : Operand.t)) ->
      Format.fprintf ppf "%s, %a %a, a tangent %a"
        (if product then "a product" else "a sum")
        Operand.pp_view o.view Operand.pp_shape s Operand.pp_view d.view)

let cast_law (product, s, (o : Operand.t), (d : Operand.t)) =
  cover "a zero-size shape" (numel s = 0);
  cover "one element" (numel s = 1);
  cover "a view operand" (o.view <> Plain);
  cover "a product" product;
  let f v =
    if not product then Nx.sum (Nx.mul v (Nx.sin v))
    else
      let row = Nx.reshape [| 1; numel s |] v in
      Nx.matmul row (Nx.reshape [| numel s; 1 |] (Nx.sin row))
  in
  let pair (Float_dtype of_) (Float_dtype at) =
    let msg what =
      Printf.sprintf "%s, %s at %s" what (D.name of_) (D.name at)
    in
    let w = Operand.make of_ s o and t = Operand.make of_ s d in
    let cast_then_f w = f (Nx.cast at w) in
    equal ~msg:(msg "a cast's tangent") bits_t
      (bits (Nx.cast at t))
      (bits (snd (Rune.jvp' (Nx.cast at) w t)));
    equal ~msg:(msg "the tangent") bits_t
      (bits (snd (Rune.jvp' f (Nx.cast at w) (Nx.cast at t))))
      (bits (snd (Rune.jvp' cast_then_f w t)));
    equal ~msg:(msg "the gradient") bits_t
      (bits (Nx.cast of_ (Rune.grad' f (Nx.cast at w))))
      (bits (Rune.grad' cast_then_f w))
  in
  List.iter (fun of_ -> List.iter (pair of_) float_dtypes) float_dtypes

(* Untracked operands

   The backward pass allocates no array of the shape of an operand its
   differentiation does not track: [run], after a run that warms the device,
   fits [budget] bytes above those the device then holds, where one more array
   of a captured matrix's shape would pass them. *)
let matrix_side = 512
let matrix_bytes = 4 * matrix_side * matrix_side

(* A float32 array of [shape] on the counted device, drawn from key [k]. *)
let counted k shape =
  let draw = Nx.Rng.normal ~key:(Nx.Rng.key k) Nx.float32 shape in
  Nx.place Memory.On.on (Nx.mul_s draw 0.05)

let fits ~msg ~budget run =
  run ();
  Memory.with_budget [ Memory.device ] ~extra:(Fun.const budget) (fun () ->
      match run () with
      | () -> ()
      | exception Rig.Out_of_memory (_, asked) ->
          failf "%s: %d more bytes pass a budget of %d, a matrix holds %d" msg
            asked budget matrix_bytes)

(* Contractions. [loss] adds a product of two factors to the product of [x] with
   [w1], a matrix it captures, and squares the product of that sum's positive
   part with [w2], captured too. Its cotangent at each product depends on the
   factors, and reaches the first sum through the product with [w2]. The
   gradient of the factors fits an eighth of a matrix. *)
let untracked ~msg call =
  let n = matrix_side and rank = 2 and batch = 2 in
  let w1 = counted 1 [| n; n |] and w2 = counted 2 [| n; n |] in
  let x = counted 3 [| batch; n |] in
  let factors = (counted 4 [| n; rank |], counted 5 [| rank; n |]) in
  let loss (a, b) =
    let h = Nx.add (Nx.matmul x w1) (Nx.matmul (Nx.matmul x a) b) in
    Nx.sum (Nx.square (Nx.matmul (Nx.maximum_s h 0.) w2))
  in
  let grad = Rune.grad (two ()) loss in
  fits ~msg ~budget:(matrix_bytes / 8) (fun () ->
      ignore (Sys.opaque_identity (call grad factors)))

let test_untracked () = untracked ~msg:"eager" (fun grad -> grad)

(* [Rune.jit] is applied in each run. A program keeps its storage from its first
   call, so the second call of one compiled function allocates nothing, and
   would fit a program that holds a matrix. *)
let test_untracked_jit () =
  Compiled.here ~on:Memory.device ();
  let calls = Rune.evaluations () in
  untracked ~msg:"compiled" (fun grad ->
      Rune.jit T.(two () @-> returns (two ())) grad);
  equal ~msg:"compiled" int 0 (Rune.evaluations () - calls)

(* Elementwise operations. [w], a captured matrix, is an operand of a product
   with a row broadcast over it, and the operand a selection takes where [keep]
   is false. The pullback of each at a cotangent allocates one array of the
   matrix's shape, the row's contribution before its sum over the rows. A
   cotangent of [w] would be a second: the pullback fits a matrix and a half. *)
let untracked_maps =
  let keep w = Nx.greater w (Nx.zeros_like w) in
  [
    ("a product", fun w row -> Nx.mul row w);
    ("a selection", fun w row -> Nx.where (keep w) row w);
  ]

let test_untracked_map (msg, f) =
  let n = matrix_side in
  let w = counted 1 [| n; n |] and row = counted 2 [| n |] in
  let ct = counted 3 [| n; n |] in
  let _, pullback = Rune.vjp' (f w) row in
  fits ~msg
    ~budget:(3 * matrix_bytes / 2)
    (fun () -> ignore (Sys.opaque_identity (pullback ct)))

(* The gradient of the row through the product's square, compiled, fits an
   eighth of a matrix. [Rune.jit] is applied in each run, as above. *)
let test_untracked_map_jit () =
  Compiled.here ~on:Memory.device ();
  let n = matrix_side in
  let w = counted 1 [| n; n |] and row = counted 2 [| n |] in
  let grad = Rune.grad' (fun row -> Nx.sum (Nx.square (Nx.mul row w))) in
  let calls = Rune.evaluations () in
  fits ~msg:"compiled" ~budget:(matrix_bytes / 8) (fun () ->
      ignore (Sys.opaque_identity (Rune.jit' grad row)));
  equal ~msg:"compiled" int 0 (Rune.evaluations () - calls)

(* Depthwise convolutions

   A convolution of one input and one output channel a group, and its transpose,
   whose loop spreads its input: their pullbacks in the input and the kernel
   pair with any tangent as the exact change of the values, the convolutions
   being linear in each, and equal the pullbacks of the same convolution by a
   kernel zero off its diagonal, which nx computes as a contraction; at strides,
   paddings that pad or cut, dilations, axes of one element and kernels that
   reach no element. Eagerly the cases draw the convolution; compiled they draw
   one of a few, each compiled once. *)

type depthwise = {
  transpose : bool;
  batch : int;
  channels : int;
  spatial : int array;
  taps : int array;
  stride : int array;
  dilation : int array;
  padding : (int * int) array;
  seed : float;
}

let pp_semi ppf () = Format.pp_print_string ppf ";"
let pp_ints = Format.pp_print_array ~pp_sep:pp_semi Format.pp_print_int

let pp_depthwise ppf d =
  let pair ppf (lo, hi) = Format.fprintf ppf "(%d, %d)" lo hi in
  Format.fprintf ppf
    "%s n %d c %d spatial [%a] taps [%a] stride [%a] dilation [%a] padding \
     [%a]"
    (if d.transpose then "conv_transpose" else "conv")
    d.batch d.channels pp_ints d.spatial pp_ints d.taps pp_ints d.stride
    pp_ints d.dilation
    (Format.pp_print_array ~pp_sep:pp_semi pair)
    d.padding

(* The windows a padded axis of [n] elements holds. *)
let windows_of n (lo, hi) k s d =
  let span = (d * (k - 1)) + 1 and e = n + lo + hi in
  if e < span then 0 else ((e - span) / s) + 1

let depthwise_gen =
  let open Gen in
  let axis =
    let+ n = int_range 1 5
    and+ k = int_range 1 3
    and+ s = int_range 1 3
    and+ d = int_range 1 2
    and+ lo = int_range (-1) 2
    and+ hi = int_range (-1) 2 in
    (n, k, s, d, (lo, hi))
  in
  with_pp pp_depthwise
  @@ let+ transpose = bool
     and+ batch = int_range 1 2
     and+ channels = int_range 2 3
     and+ axes = list ~size:(int_range 1 2) axis
     and+ seed = float_range 0. 6. in
     let axes = Array.of_list axes in
     let get f = Array.map f axes in
     {
       transpose;
       batch;
       channels;
       spatial = get (fun (n, _, _, _, _) -> n);
       taps = get (fun (_, k, _, _, _) -> k);
       stride = get (fun (_, _, s, _, _) -> s);
       dilation = get (fun (_, _, _, d, _) -> d);
       padding = get (fun (_, _, _, _, p) -> p);
       seed;
     }

let depthwise_conv d ~groups x w =
  let stride = d.stride and dilation = d.dilation and padding = d.padding in
  if d.transpose then Nx.conv_transpose ~groups ~stride ~dilation ~padding x w
  else Nx.conv ~groups ~stride ~dilation ~padding x w

(* The pullbacks of [d] at [(x, w)] of [ybar], eagerly. *)
let depthwise_pullback d x w ybar =
  let f (x, w) = depthwise_conv d ~groups:d.channels x w in
  let _, pb = Rune.vjp T.(pair tensor tensor) T.tensor f (x, w) in
  pb ybar

let depthwise_law ~how pull d =
  let counts =
    Array.init (Array.length d.spatial) (fun i ->
        windows_of d.spatial.(i) d.padding.(i) d.taps.(i) d.stride.(i)
          d.dilation.(i))
  in
  cover "a window" (Array.for_all (fun t -> t > 0) counts);
  cover "an axis of one element" (Array.mem 1 d.spatial);
  cover "a stride" (Array.exists (fun s -> s > 1) d.stride);
  cover "a dilation" (Array.exists (fun s -> s > 1) d.dilation);
  cover "a padding that cuts"
    (Array.exists (fun (lo, hi) -> lo < 0 || hi < 0) d.padding);
  cover "conv_transpose" d.transpose;
  (* conv_transpose's input is a convolution's result, of [counts]. *)
  if d.transpose && Array.mem 0 counts then ()
  else begin
    cover "no window" (Array.mem 0 counts);
    let c = d.channels in
    let x_spatial = if d.transpose then counts else d.spatial in
    let xs = Array.concat [ [| d.batch |]; x_spatial; [| c |] ] in
    let ws = Array.concat [ [| c |]; d.taps; [| 1 |] ] in
    let filled seed s =
      Nx.create f64 s (spread seed (Array.fold_left ( * ) 1 s))
    in
    let x = filled d.seed xs and w = filled (d.seed +. 1.) ws in
    let conv = depthwise_conv d in
    let depthwise (x, w) = conv ~groups:c x w in
    (* [w] on the diagonal of a kernel of [c] input channels. *)
    let diagonal (x, w) =
      let eye =
        Nx.reshape
          (Array.concat [ [| c |]; Array.map (fun _ -> 1) d.taps; [| c |] ])
          (Nx.eye f64 c)
      in
      let square = Array.concat [ [| c |]; d.taps; [| c |] ] in
      conv ~groups:1 x (Nx.mul (Nx.broadcast_to square w) eye)
    in
    let y = depthwise (x, w) in
    let ybar = filled (d.seed +. 2.) (Nx.shape y) in
    let sum_abs t = sum_abs (Nx.to_array t) in
    let size =
      sum_abs ybar *. (sum_abs x +. sum_abs w +. 1.) *. (sum_abs w +. 1.)
    in
    let close msg a b =
      let a = Nx.to_array a and b = Nx.to_array b in
      equal ~msg:(msg ^ " length") int (Array.length a) (Array.length b);
      Array.iteri
        (fun i ai ->
          at_most ~msg float_exact
            ~than:((0x1p-40 *. size) +. 0x1p-1000)
            (Float.abs (ai -. b.(i))))
        a
    in
    let pair_with a b = Nx.item [] (Nx.sum (Nx.mul a b)) in
    let check how (xbar, wbar) =
      (* The exact change along a tangent, that of a linear map. *)
      let u = filled (d.seed +. 3.) xs and v = filled (d.seed +. 4.) ws in
      let change f = pair_with ybar (Nx.sub f y) in
      at_most ~msg:(how ^ ": <x̄, u> is the change along u") float_exact
        ~than:((0x1p-40 *. size *. 4.) +. 0x1p-1000)
        (Float.abs (pair_with xbar u -. change (depthwise (Nx.add x u, w))));
      at_most ~msg:(how ^ ": <w̄, v> is the change along v") float_exact
        ~than:((0x1p-40 *. size *. 4.) +. 0x1p-1000)
        (Float.abs (pair_with wbar v -. change (depthwise (x, Nx.add w v))));
      (* The contraction's pullback in both of conv_transpose's arguments
         raises: one at a time. *)
      let in_x x = diagonal (x, w) and in_w w = diagonal (x, w) in
      let pull f a = snd (Rune.vjp' f a) ybar in
      close (how ^ ": x̄ is the contraction's") xbar (pull in_x x);
      close (how ^ ": w̄ is the contraction's") wbar (pull in_w w)
    in
    check how (pull x w ybar)
  end

let depthwise_eager d = depthwise_law ~how:"eager" (depthwise_pullback d) d

(* Convolutions that reach each case the law covers. *)
let depthwise_programs =
  let d transpose batch channels spatial taps stride dilation padding =
    {
      transpose;
      batch;
      channels;
      spatial;
      taps;
      stride;
      dilation;
      padding;
      seed = 0.;
    }
  in
  [|
    d false 1 2 [| 5 |] [| 3 |] [| 2 |] [| 1 |] [| (1, 1) |];
    d false 2 3 [| 4; 1 |] [| 2; 1 |] [| 1; 1 |] [| 2; 1 |]
      [| (0, -1); (0, 0) |];
    d true 1 2 [| 3 |] [| 2 |] [| 3 |] [| 1 |] [| (0, 0) |];
    (* A dilated window of 5 over 2 elements: no window. *)
    d false 1 2 [| 2 |] [| 3 |] [| 1 |] [| 2 |] [| (0, 0) |];
    d true 2 3 [| 4; 3 |] [| 3; 2 |] [| 1; 2 |] [| 1; 2 |] [| (2, -1); (1, 0) |];
  |]

let depthwise_compiled =
  Array.map
    (fun d ->
      lazy
        (Rune.jit
           T.(tensor @-> tensor @-> tensor @-> returns (pair tensor tensor))
           (depthwise_pullback d)))
    depthwise_programs

(* A program and the seed of its operands. *)
let depthwise_drawn =
  let open Gen in
  let pp ppf (i, seed) =
    pp_depthwise ppf { (depthwise_programs.(i)) with seed }
  in
  with_pp pp
    (let+ i = int_range 0 (Array.length depthwise_programs - 1)
     and+ seed = float_range 0. 6. in
     (i, seed))

let depthwise_examples =
  List.init (Array.length depthwise_programs) (fun i -> (i, 1.5))

let depthwise_jit (i, seed) =
  Compiled.here ();
  let pull x w ybar = Lazy.force depthwise_compiled.(i) x w ybar in
  depthwise_law ~how:"compiled" pull { (depthwise_programs.(i)) with seed }

(* An element of the input that one window reads receives its term, [-0.]
   included, and one no window reads [+0.]; a tap that reads padding gives no
   term, even of an infinite weight. *)
let test_depthwise_zeros () =
  Compiled.here ();
  let x = Nx.create f64 [| 1; 4; 1 |] [| 1.; 2.; 3.; 4. |] in
  let check msg want ~stride ~padding w =
    let w = Nx.create f64 [| 1; Array.length w; 1 |] w in
    let f x =
      let y = Nx.conv ~groups:1 ~stride ~padding x w in
      Nx.sum (Nx.mul y (Nx.full_like y (-0.)))
    in
    equal ~msg signed want (with_signs (Rune.grad' f x));
    let g = Rune.jit T.(tensor @-> returns tensor) (Rune.grad' f) in
    equal ~msg:(msg ^ ", compiled") signed want (with_signs (g x))
  in
  let neg = (true, -0.) and pos = (false, 0.) in
  check "windows apart" [| neg; neg; neg; neg |] ~stride:[| 2 |]
    ~padding:[| (0, 0) |] [| 1.; 1. |];
  check "taps apart" [| neg; pos; neg; pos |] ~stride:[| 2 |]
    ~padding:[| (0, 0) |] [| 1. |];
  (* Element 3 is tap 1 of window 3 alone; tap 0 of a fourth window would
     read past the padding. *)
  let w = Nx.create f64 [| 1; 2; 1 |] [| Float.infinity; 2. |] in
  let ybar = Nx.create f64 [| 1; 4; 1 |] [| 1.; 1.; 1.; 3. |] in
  let pull x =
    let _, pb =
      Rune.vjp' (fun x -> Nx.conv ~padding:[| (1, 0) |] x w) x
    in
    pb ybar
  in
  let last g = Nx.item [ 0; 3; 0 ] g in
  equal ~msg:"the last element's term alone" float_exact 6. (last (pull x));
  let g = Rune.jit T.(tensor @-> returns tensor) pull in
  equal ~msg:"compiled" float_exact 6. (last (g x))

let () =
  exit
    (run "rune grad"
       [
         group "adjoint" adjoint_props;
         group "complex adjoint" complex_props;
         group "jacrev' is jacfwd' at ties and zeros" kink_props;
         group "finite gradients of composed functions" finite_cases;
         prop "hypot's gradient is (x / r, y / r)" hypot_gen hypot_law;
         prop "softmax's and log_softmax's gradients" normalised_gen
           normalised_law;
         prop "softmax's and log_softmax's gradients under where" where_gen
           where_law;
         prop "under where at float32, as float64's" where_gen
           (where_narrow_law Nx.float32 0x1p-24);
         prop "under where at float16, as float64's" where_gen
           (where_narrow_law Nx.float16 0x1p-11);
         prop "under where at bfloat16, as float64's" where_gen
           (where_narrow_law Nx.bfloat16 0x1p-8);
         prop "a cast casts its tangent, and its cotangent back" cast_gen
           cast_law;
         group "depthwise convolutions"
           [
             prop "pullbacks of a depthwise conv" depthwise_gen depthwise_eager;
             prop ~examples:depthwise_examples
               "compiled pullbacks of a depthwise conv" depthwise_drawn
               depthwise_jit;
             test "signs of zero and padded taps" test_depthwise_zeros;
           ];
         group "conventions"
           [
             test "complex gradients" test_complex;
             test "kinks" test_kinks;
             test "softmax's and log_softmax's compiled gradients"
               test_normalised_jit;
             test "softmax's and log_softmax's mapped gradients"
               test_normalised_vmap;
             test "values alone at repeated values" test_repeated_values;
             prop "softplus's gradient is the logistic function"
               ~examples:softplus_specials
               softplus_points softplus_law;
             test "selections" test_selections;
             test "signs of zero" test_zeros;
             test "signs of zero through reads of regions" test_region_zeros;
             cases "a construct gives +0. where its function reads none"
               ~id:(fun c -> c.construct)
               construct_reads construct_zeros;
             test "signs of zero through movements" test_moved_zeros;
             test "a part of a broadcast sums its copies" test_broadcast_part;
             prop ~count:300 ~examples:moved_parts_examples
               "a movement's parts give each element what reaches it"
               moved_parts_gen moved_parts_law;
             prop ~examples:regions_eager_examples
               "reads of regions sum each element's contributions" reads_gen
               regions_eager;
             prop ~examples:regions_examples
               "compiled reads of regions sum each element's contributions"
               regions_drawn regions_jit;
             cases
               "compiled reads of regions at constant scales sum each \
                element's contributions"
               ~id:(Format.asprintf "%a" pp_reads)
               regions_constant_rows regions_constant;
             prop ~count:40
               "reads that all share an element cost a few operations each"
               (Gen.int_range 1 16) overlapping_law;
             test "a truncated normal's bounds" test_draws;
             prop ~count:6 ~examples:dirichlet_examples
               "a dirichlet draw's tangents and gradient in its concentrations"
               dirichlet_gen dirichlet_law;
             test "a dirichlet draw's gradient against differences"
               test_dirichlet_differences;
             test "the logarithms' gradients below zero too" test_logarithms;
             prop "sinc's derivative, near 0 and at integers too"
               ~examples:sinc_examples sinc_gen sinc_law;
             test "sinc's derivatives at 0 are its series'" test_sinc_at_zero;
           ];
         group "interface"
           [
             test "integer, unused and captured parameters" test_zero_gradients;
             test "an objective of one element" test_one_element;
             test "value_and_grad" test_value_and_grad;
             test "value_and_grad_aux" test_aux;
             test "an exception of the function passes through unchanged"
               test_exception;
             test "a pullback" test_pullback;
             test "an integer cotangent" test_int_cotangent;
             test "one array at two leaves" test_two_leaves;
             test "a gradient after a contraction" test_contraction_fresh;
             cases "a cotangent given as it stands"
               ~id:(fun (name, _, _) -> name)
               given test_given;
             test "through a Q8_0 product" (test_quantised Quants.Q8_0);
             test "through a Q6_K product" (test_quantised Quants.Q6_K);
             test "through a Q4_K product of float32 rows"
               (test_quantised Quants.Q4_K);
             test "through a Q4_K product of bfloat16 rows that share a matrix"
               test_quantised_q4_k;
             test "through a product from an init" test_quantised_init;
             test "the primal of a Q4_K expert product traced is its eager bits"
               test_quantised_q4_k_routed;
             prop ~count:40
               "through rows by their matrices from an init, against finite \
                differences"
               rows_init_gen rows_init_law;
             cases "through a double-word number"
               ~id:(fun c -> c.wide)
               wide_cases test_wide;
             test "nesting" test_nesting;
             test "a read reads the primal" test_read;
             test "detach" test_detach;
             test "totals" test_total;
             test "placement" test_placement;
             test "a take of split positions" test_cut_take;
             test "jacrev'" test_jacrev;
             test "check_grads" test_check_grads;
           ];
         group "convolutions"
           [
             prop "pullbacks in both operands" ~examples:conv_examples conv_gen
               (conv_law eager_pullback);
             prop "compiled pullbacks in both operands"
               ~examples:conv_drawn_examples conv_drawn conv_jit;
             test "conv_transpose of three channels at stride 2"
               test_spread_channels;
           ];
         cases "scans of a constant from a carry"
           ~id:(fun s -> s.name)
           constant_scans test_constant_scan;
         group "placement"
           [
             test "a reduction's cotangent meets a cut" test_cut_residual;
             test "two contributions cut differently" test_two_cuts;
             test "movements" test_movements;
             test "data parallel" test_data_parallel;
             test "given elsewhere" test_given_elsewhere;
             test "Jacobians" test_jacobians;
             prop ~count:200 "where nx routes the forward pass" law_gen
               law_placed;
           ];
         cases "errors" ~id:(fun (n, _, _) -> n) errors test_error;
         stateful ~domains:2 ~count:30 ~steps:8
           "results on two domains are one domain's" domain_commands;
         group "jit"
           [
             prop ~examples:jit_examples
               "grad of jit and jit of grad of exact functions" jit_cases
               law_jit;
           ];
         group "memory"
           [
             test "a map's residuals are its loads" test_residuals;
             test "a contraction's untracked operand has no cotangent"
               test_untracked;
             test "a contraction's untracked operand has no cotangent, compiled"
               test_untracked_jit;
             cases "an elementwise untracked operand has no cotangent" ~id:fst
               untracked_maps test_untracked_map;
             test "an elementwise untracked operand has no cotangent, compiled"
               test_untracked_map_jit;
           ];
       ])
