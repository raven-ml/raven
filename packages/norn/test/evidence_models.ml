(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Models whose evidence is known in closed form, for the evidence laws: a prior
   and a likelihood of one point, prior draws, and ln Z. *)

let f64 = Nx.scalar Nx.float64

(* [at_points f x] is the density [f] at each point of [x], by a map. *)
let at_points f x = Rune.vmap Nx.Ptree.(tensor @-> returns tensor) f x

type model = {
  name : string;
  prior : Nx.host Nx.float64_t -> Nx.host Nx.float64_t;
  likelihood : Nx.host Nx.float64_t -> Nx.host Nx.float64_t;
  draw : Nx.host Nx.Rng.key -> int -> Nx.host Nx.float64_t;
      (* [n] prior draws *)
  log_z : float;
}

(* A uniform prior on the cube [-5, 5]^d. *)
let cube d =
  let log_volume = float_of_int d *. Float.log 10. in
  let prior x =
    let inside = Nx.all (Nx.less_equal (Nx.abs x) (f64 5.)) in
    Nx.where inside (f64 (-.log_volume)) (f64 Float.neg_infinity)
  in
  let draw k n =
    Nx.mul_s (Nx.sub_s (Nx.Rng.uniform ~key:k Nx.float64 [| n; d |]) 0.5) 10.
  in
  (prior, draw, log_volume)

(* [normal_at x mu sigma] is the log density of N(mu, sigma² I) at [x]. *)
let normal_at x mu sigma =
  let d = float_of_int (Nx.shape x).(0) in
  let r = Nx.sum (Nx.square (Nx.sub x mu)) in
  Nx.sub_s
    (Nx.mul_s r (-0.5 /. (sigma *. sigma)))
    (d *. (Float.log sigma +. (0.5 *. Float.log (2. *. Float.pi))))

(* A Gaussian likelihood of scale 0.5 under the cube in ten dimensions; the cube
   holds all but 1e-20 of its mass, so [Z] is the cube's inverse volume. *)
let gaussian =
  let prior, draw, log_volume = cube 10 in
  {
    name = "a Gaussian under a uniform prior in ten dimensions";
    prior;
    likelihood = (fun x -> normal_at x (Nx.zeros Nx.float64 [| 10 |]) 0.5);
    draw;
    log_z = -.log_volume;
  }

(* An equal mixture of two Gaussians of scale 0.3, at -2 and 2 on the first
   axis, under the square. *)
let mixture =
  let prior, draw, log_volume = cube 2 in
  let at m = Nx.create Nx.float64 [| 2 |] [| m; 0. |] in
  {
    name = "a mixture of two Gaussians";
    prior;
    likelihood =
      (fun x ->
        Nx.sub_s
          (Nx.logsumexp ~axes:[ 0 ]
             (Nx.stack ~axis:0
                [ normal_at x (at (-2.)) 0.3; normal_at x (at 2.) 0.3 ]))
          (Float.log 2.));
    draw;
    log_z = -.log_volume;
  }

(* A banana: x1 ~ N(0, 1) and x2 ~ N(x1², 0.1²), under the uniform prior on [-4,
   4] × [-2, 18]. The box holds x2's mass at every x1 inside it, so [Z] is
   [P(|x1| <= 4)] over the box's volume, 160, and x1's posterior is the standard
   normal cut to [-4, 4]. A slice move follows its curved ridge slowly, so a
   replacement stays correlated with the point it starts from. *)
let banana =
  let lo = Nx.create Nx.float64 [| 2 |] [| -4.; -2. |]
  and hi = Nx.create Nx.float64 [| 2 |] [| 4.; 18. |] in
  let log_volume = Float.log 160. in
  let prior x =
    let inside =
      Nx.logical_and
        (Nx.all (Nx.greater_equal x lo))
        (Nx.all (Nx.less_equal x hi))
    in
    Nx.where inside (f64 (-.log_volume)) (f64 Float.neg_infinity)
  in
  let width = 0.1 in
  let likelihood x =
    let x1 = Nx.get [ 0 ] x and x2 = Nx.get [ 1 ] x in
    let r = Nx.div_s (Nx.sub x2 (Nx.square x1)) width in
    Nx.sub_s
      (Nx.mul_s (Nx.add (Nx.square x1) (Nx.square r)) (-0.5))
      (Float.log (2. *. Float.pi *. width))
  in
  let draw k n =
    Nx.add lo
      (Nx.mul (Nx.sub hi lo) (Nx.Rng.uniform ~key:k Nx.float64 [| n; 2 |]))
  in
  (* P(|x1| <= 4) = 1 - erfc (4 / sqrt 2). *)
  let inside = 1. -. Float.erfc (4. /. Float.sqrt 2.) in
  {
    name = "a banana";
    prior;
    likelihood;
    draw;
    log_z = Float.log inside -. log_volume;
  }

(* x ~ N(0, 1), y_i ~ N(x, 1) for the five points y: marginally y ~ N(0, I + 1
   1ᵀ), whose log density is the evidence. *)
let conjugate =
  let y = [| 0.8; 1.9; 1.1; 0.4; 1.5 |] in
  let m = float_of_int (Array.length y) in
  let sum = Array.fold_left ( +. ) 0. y in
  let sq = Array.fold_left (fun s y -> s +. (y *. y)) 0. y in
  (* (I + 1 1ᵀ)⁻¹ = I - 1 1ᵀ / (m + 1), det = m + 1. *)
  let log_z =
    (-0.5 *. (sq -. (sum *. sum /. (m +. 1.))))
    -. (0.5 *. Float.log (m +. 1.))
    -. (0.5 *. m *. Float.log (2. *. Float.pi))
  in
  let yt = Nx.create Nx.float64 [| Array.length y |] y in
  {
    name = "a conjugate normal";
    prior = (fun x -> normal_at x (Nx.zeros Nx.float64 [| 1 |]) 1.);
    likelihood =
      (fun x ->
        let r = Nx.sum (Nx.square (Nx.sub yt x)) in
        Nx.sub_s (Nx.mul_s r (-0.5)) (0.5 *. m *. Float.log (2. *. Float.pi)));
    draw = (fun k n -> Nx.Rng.normal ~key:k Nx.float64 [| n; 1 |]);
    log_z;
  }

(* A likelihood that is 0 outside [-1, 1]: N(0, 0.3²) inside, under the uniform
   prior on [-5, 5]. Four in five prior draws have no likelihood. [Z] is the
   normal's mass inside over the prior's width, 10. *)
let truncated =
  let prior, draw, log_volume = cube 1 in
  let sigma = 0.3 in
  {
    name = "a normal likelihood cut to [-1, 1]";
    prior;
    likelihood =
      (fun x ->
        Nx.where
          (Nx.all (Nx.less_equal (Nx.abs x) (f64 1.)))
          (normal_at x (Nx.zeros Nx.float64 [| 1 |]) sigma)
          (f64 Float.neg_infinity));
    draw;
    log_z =
      Float.log (1. -. Float.erfc (1. /. (sigma *. Float.sqrt 2.)))
      -. log_volume;
  }

(* [constant c] is the likelihood [e^c] everywhere under the standard normal
   prior: [Z = e^c], and the posterior is the prior. *)
let constant c =
  {
    name = Printf.sprintf "a constant likelihood of %g" c;
    prior = (fun x -> normal_at x (Nx.zeros Nx.float64 [| 1 |]) 1.);
    likelihood = (fun _ -> f64 c);
    draw = (fun k n -> Nx.Rng.normal ~key:k Nx.float64 [| n; 1 |]);
    log_z = c;
  }

(* A likelihood of 1 on [-1, 1] and 0 outside, under the uniform prior on [-5,
   5]: every point of nonzero likelihood ties. [Z] is the prior's mass on [-1,
   1], 0.2, and the posterior is the prior cut to it. *)
let indicator =
  let prior, draw, log_volume = cube 1 in
  {
    name = "a likelihood of 1 on [-1, 1] and 0 outside";
    prior;
    likelihood =
      (fun x ->
        Nx.where
          (Nx.all (Nx.less_equal (Nx.abs x) (f64 1.)))
          (f64 0.) (f64 Float.neg_infinity));
    draw;
    log_z = Float.log 2. -. log_volume;
  }

(* Evidence laws *)

open Windtrap

let stop =
  Testable.structural ~pp:(fun ppf -> function
    | Norn.Evidence.Converged -> Format.pp_print_string ppf "Converged"
    | Remaining r -> Format.fprintf ppf "Remaining %.17g" r
    | Temperature b -> Format.fprintf ppf "Temperature %.17g" b)

let ln_z z = Nx.item [] (Norn.Evidence.log_evidence z)
let error z = Nx.item [] (Norn.Evidence.error z)

(* For 200, 20 and 16 independent normal estimates with a common standard error,
   the mean misses the truth by more than three estimated standard errors with
   probability 0.30%, 0.74% and 0.90% (Student's t). The spread falls outside
   half to twice the common error with probability 1.7e-29, 3.9e-4 and 1.6e-3
   respectively (χ²). *)
let check_log_z m values errors =
  let n = float_of_int (Array.length values) in
  let mean xs =
    Array.fold_left ( +. ) 0. xs /. float_of_int (Array.length xs)
  in
  let estimate = mean values in
  let spread =
    Float.sqrt
      (Array.fold_left (fun s v -> s +. ((v -. estimate) ** 2.)) 0. values
      /. (n -. 1.))
  in
  subtest "mean ln Z is within three standard errors of the truth" (fun () ->
      at_most float_exact
        ~than:(3. *. spread /. Float.sqrt n)
        ~msg:(Printf.sprintf "mean ln Z %g, the truth %g" estimate m.log_z)
        (Float.abs (estimate -. m.log_z)));
  subtest "the spread of ln Z agrees with its error" (fun () ->
      let ratio = spread /. mean errors in
      let msg = "the spread of ln Z over the mean error" in
      greater float_exact ~than:0.5 ~msg ratio;
      less float_exact ~than:2. ~msg ratio)

(* Map the sampler over independent keys. Only the estimates, their errors and
   the convergence flags need to leave the compiled run. *)
let log_z_test ~n ~key m sample =
  test m.name (fun () ->
      Compiled.here ();
      let one k =
        let z = sample k in
        Norn.Evidence.(log_evidence z, error z, converged z)
      in
      let signature =
        Nx.Ptree.(Nx.Rng.ptree @-> returns (triple tensor tensor tensor))
      in
      let values, errors, converged =
        Rune.jit signature (Rune.vmap signature one) (Nx.Rng.split_batch ~n key)
      in
      subtest "every run converges" (fun () ->
          equal (array bool) (Array.make n true) (Nx.to_array converged));
      check_log_z m (Nx.to_array values) (Nx.to_array errors))
