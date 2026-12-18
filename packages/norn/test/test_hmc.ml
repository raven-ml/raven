(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Windtrap
module H = Norn.Hmc

let t = Nx.Ptree.tensor
let dim = 2

(* A correlated, skewed target: a banana. Its exact draws are [a] standard
   normal and [b = 0.3 a² + z / 2]. *)
let banana x =
  let a = Nx.get [ 0 ] x and b = Nx.get [ 1 ] x in
  let b' = Nx.sub b (Nx.mul_s (Nx.square a) 0.3) in
  Nx.mul_s (Nx.add (Nx.square a) (Nx.mul_s (Nx.square b') 4.)) (-0.5)

(* A standard normal, at a point. *)
let normal x = Nx.mul_s (Nx.sum (Nx.square x)) (-0.5)
let start c = Nx.Rng.normal ~key:(Nx.Rng.key 21) Nx.float64 [| c; dim |]
let floats x = Nx.to_array x
let row0 x = floats (Nx.slice [ Nx.I 0 ] x)

let draws (d : Nx.host Nx.float64_t Norn.Draws.t) =
  floats (d :> Nx.host Nx.float64_t)

(* A diagonal geometry and its color map [m + s z]. One narrower than the
   banana, so that a unit step is short, and one wider, so that trajectories
   diverge and are rejected. *)
type geometry = {
  g : (Nx.host Nx.float64_t, Nx.float64_elt, Nx.host) Norn.Gaussian.t;
  m : Nx.host Nx.float64_t;
  s : Nx.host Nx.float64_t;
}

let geometry_of scale =
  let m = Nx.create Nx.float64 [| dim |] [| 0.1; -0.2 |] in
  let s = Nx.create Nx.float64 [| dim |] scale in
  { g = Norn.Gaussian.diagonal t Nx.float64 ~mean:m ~scale:s; m; s }

let narrow = geometry_of [| 0.4; 0.2 |]
let wide = geometry_of [| 3.; 1.5 |]
let color geometry z = Nx.add geometry.m (Nx.mul geometry.s z)
let whiten geometry x = Nx.div (Nx.sub x geometry.m) geometry.s

(* [rank s] is the number of directions of the chains' geometry. *)
let rank (s : (_, _, _) H.state) =
  Nx.Ptree.fold (Norn.Gaussian.ptree t)
    (fun p x r ->
      if Nx.Ptree.Path.to_string p = "variances" then (Nx.shape x).(0) else r)
    s.geometry (-1)

(* [with_scalar name v s] is [s] with its scalar [name] at [v]. *)
let with_scalar name v s =
  Nx.Ptree.map (H.ptree t)
    (fun p x ->
      if Nx.Ptree.Path.to_string p <> name then x
      else Nx.cast (Nx.dtype x) (Nx.scalar Nx.float64 v))
    s

let with_step_size = with_scalar "step_size"
let with_length = with_scalar "length"

(* init *)

let init =
  group "init"
    [
      test "a density that returns other than a 0-d tensor is refused"
        (fun () ->
          raises
            (Invalid_argument
               "Norn.Hmc.init: the density returned shape [2] at a point; a \
                density returns one log density, shape [], and what it \
                captures is the same at every point: give each problem's data \
                to a map around the run") (fun () ->
              H.init t (fun x -> Nx.neg (Nx.square x)) (start 4)));
      test "a start where the density is -inf is refused, naming the chain"
        (fun () ->
          let walled x =
            let a = Nx.get [ 0 ] x in
            Nx.where (Nx.greater_s a 50.)
              (Nx.full_like a Float.neg_infinity)
              (banana x)
          in
          let x =
            Nx.set [ Nx.I 1; Nx.I 0 ] (Nx.scalar Nx.float64 100.) (start 4)
          in
          raises
            (Invalid_argument
               "Norn.Hmc.init: the density is -inf at chain 1; a chain starts \
                where its density is finite") (fun () -> H.init t walled x));
      test "a tensor that is not a float is refused, naming its path" (fun () ->
          let u = Nx.Ptree.(pair tensor tensor) in
          let x = (start 4, Nx.zeros Nx.int32 [| 4 |]) in
          raises_match (Exn.invalid_arg ~sub:"Norn.Hmc.init: 1 is int32")
            (fun () -> H.init u (fun (x, _) -> banana x) x));
      test "float tensors of two dtypes are refused" (fun () ->
          let u = Nx.Ptree.(pair tensor tensor) in
          let x = (start 4, Nx.cast Nx.float32 (start 4)) in
          raises_match (Exn.invalid_arg ~sub:"Norn.Hmc.init") (fun () ->
              H.init u (fun (x, _) -> banana x) x));
      (* The message prints the shortest decimal that reads back, the same on
         every system: the C library's [%g] wrote 1e+06, 1e+006 under
         mingw-w64. *)
      cases "an acceptance outside (0, 1) is refused" ~id:Fun.id
        [ "0"; "1"; "1000000"; "-4.58e-72"; "nan" ] (fun text ->
          raises
            (Invalid_argument
               (Printf.sprintf "Norn.Hmc.init: accept = %s is not in (0, 1)"
                  text))
            (fun () -> H.init t ~accept:(float_of_string text) banana (start 2)));
      test "a negative rank is refused" (fun () ->
          raises_match (Exn.invalid_arg ~sub:"Norn.Hmc.init: rank") (fun () ->
              H.init t ~rank:(-1) banana (start 2)));
      test "the defaults are an acceptance of 0.8, step and length 1, rank 2"
        (fun () ->
          let s = H.init t banana (start 2) in
          equal float_exact 0.8 (Nx.item [] s.accept);
          equal float_exact 1. (Nx.item [] s.step_size);
          equal float_exact 1. (Nx.item [] s.length);
          equal int 2 (rank s));
      test "a rank above a chain's float elements is that number" (fun () ->
          let s =
            H.init t ~rank:2 normal
              (Nx.create Nx.float64 [| 2; 1 |] [| 1.; 2. |])
          in
          equal int 1 (rank s));
      (* -x²/2 has gradient -x. Over chains (4, 0.5, 0) and (0, 2, 0) the mean
         is (2, 1.25, 0), and the gradient's root mean square sqrt 8, sqrt 2.125
         and 0: variance 1e20 where it is 0. *)
      test
        "the default geometry is centred on the chains' mean, of variance 1 / \
         rms grad clipped" (fun () ->
          let x =
            Nx.create Nx.float64 [| 2; 3 |] [| 4.; 0.5; 0.; 0.; 2.; 0. |]
          in
          let s = H.init t ~rank:0 normal x in
          equal (array float_exact) [| 2.; 1.25; 0. |]
            (floats (Norn.Gaussian.mean t s.geometry));
          equal
            (array (float_rel ~rel:1e-15 ~abs:0.))
            [| 1. /. Float.sqrt 8.; 1. /. Float.sqrt 2.125; 1e20 |]
            (floats (Norn.Gaussian.variance t s.geometry)));
      test "a stacked geometry is refused" (fun () ->
          let stack =
            Rune.vmap
              Nx.Ptree.(tensor @-> returns (Norn.Gaussian.ptree t))
              (fun m ->
                Norn.Gaussian.diagonal t Nx.float64 ~mean:m ~scale:narrow.s)
              (start 4)
          in
          raises
            (Invalid_argument
               "Norn.Hmc.init: the geometry holds 4 Gaussians; pass one, and \
                give each problem its own in a map over runs")
            (fun () -> H.init t ~geometry:stack banana (start 4)));
      (* Warmup fits the larger of [rank] and the geometry's directions. *)
      test "a given geometry gets rank's directions, of variance 1" (fun () ->
          let s = H.init t ~geometry:narrow.g banana (start 3) in
          equal int 2 (rank s);
          let along =
            Nx.Ptree.fold (Norn.Gaussian.ptree t)
              (fun p x v ->
                if Nx.Ptree.Path.to_string p = "variances" then
                  Some (floats (Nx.cast Nx.float64 x))
                else v)
              s.geometry None
          in
          equal (array float_exact) [| 1.; 1. |] (Option.get along));
      test "a diagonal of a mean on a chain axis is refused" (fun () ->
          let g =
            Norn.Gaussian.diagonal t Nx.float64 ~mean:(start 4)
              ~scale:(Nx.ones Nx.float64 [| 4; dim |])
          in
          raises
            (Invalid_argument
               "Norn.Hmc.init: the geometry's mean has shape [4; 2], a \
                point's [2]")
            (fun () -> H.init t ~geometry:g banana (start 4)));
      test "a geometry of more directions than rank keeps them in warmup"
        (fun () ->
          let g =
            Norn.Gaussian.low_rank t ~mean:narrow.m ~scale:narrow.s
              ~directions:(Nx.create Nx.float64 [| 1; dim |] [| 0.6; 0.8 |])
              ~variances:(Nx.create Nx.float64 [| 1 |] [| 2. |])
          in
          let s = H.init t ~rank:0 ~geometry:g banana (start 4) in
          equal int ~msg:"init" 1 (rank s);
          let s = H.warmup t banana (Nx.Rng.key 5) ~steps:150 s in
          equal int ~msg:"warmup" 1 (rank s));
      (* [-sqrt |x_0|] has an infinite slope at [x_0 = 0], chain 1's start. *)
      test "a gradient not finite at a chain is refused, naming it" (fun () ->
          let kinked x =
            Nx.sub (normal x) (Nx.sqrt (Nx.abs (Nx.get [ 0 ] x)))
          in
          let x =
            Nx.set [ Nx.I 1; Nx.I 0 ] (Nx.scalar Nx.float64 0.) (start 4)
          in
          raises
            (Invalid_argument
               "Norn.Hmc.init: the density's gradient is not finite at \
                chain 1; a chain starts where its gradient is finite")
            (fun () -> H.init t kinked x));
    ]

(* step

   A transition from the .mli's description and its Keys paragraph, in whitened
   coordinates. *)

(* The banana in whitened coordinates and its gradient, at one chain. *)
let eval geometry z =
  let l, g =
    Rune.value_and_grad'
      (fun z -> banana (color geometry z))
      (Nx.create Nx.float64 [| dim |] z)
  in
  (Nx.item [] l, floats g)

let dot a b =
  let s = ref 0. in
  Array.iteri (fun i x -> s := !s +. (x *. b.(i))) a;
  !s

let axpy h x y = Array.mapi (fun i y -> y +. (h *. x.(i))) y
let uniform key = Nx.item [] (Nx.Rng.uniform ~key Nx.float64 [||])

type reference = {
  z : float array;
  g : float array;
  lp : float;
  h0 : float;
  steps : int;
  alpha : float;
  diverged : bool;
  accepted : bool;
}

(* [reference geometry ~eps ~n key z0] is chain [key]'s transition of [n]
   leapfrog steps of [eps] from [z0]. *)
let reference geometry ~eps ~n key z0 =
  let p0 =
    floats
      (Nx.Rng.normal
         ~key:(Nx.Rng.fold_in (Nx.Rng.fold_in key 0) 0)
         Nx.float64 [| dim |])
  in
  let lp0, g0 = eval geometry z0 in
  let h0 = (0.5 *. dot p0 p0) -. lp0 in
  let rec go i z p g lp =
    if i = n then (z, p, g, lp, i, false)
    else
      let p' = axpy (eps /. 2.) g p in
      let z' = axpy eps p' z in
      if not (Array.for_all Float.is_finite z') then (z, p, g, lp, i + 1, true)
      else
        let lp', g' = eval geometry z' in
        let p' = axpy (eps /. 2.) g' p' in
        let h = (0.5 *. dot p' p') -. lp' in
        let error = if Float.is_nan h then Float.infinity else h -. h0 in
        if error > 1000. then (z, p, g, lp, i + 1, true)
        else go (i + 1) z' p' g' lp'
  in
  let z, p, g, lp, steps, diverged = go 0 z0 p0 g0 lp0 in
  let alpha =
    if diverged then 0.
    else Float.min 1. (Float.exp (h0 -. ((0.5 *. dot p p) -. lp)))
  in
  let accepted = uniform (Nx.Rng.fold_in key 1) < alpha in
  {
    z = (if accepted then z else z0);
    g = (if accepted then g else g0);
    lp = (if accepted then lp else lp0);
    h0;
    steps;
    alpha;
    diverged;
    accepted;
  }

(* The shared count: [ceil (u length / eps)], [u] twice the jitter's uniform,
   between 1 and 1024. *)
let leapfrogs key ~length ~eps =
  let u = 2. *. uniform (Nx.Rng.fold_in key 1) in
  Float.to_int
    (Float.min 1024. (Float.max 1. (Float.ceil (u *. length /. eps))))

let chains = 4

(* The 60 values of (narrow geometry, step size, key) are checked whole. *)
let transition =
  prop ~count:60 "a transition is n leapfrog steps and a Metropolis acceptance"
    Gen.(triple bool (int_range 0 2) (int_range 0 9))
  @@ fun (is_narrow, size, seed) ->
  let geometry = if is_narrow then narrow else wide in
  let eps = [| 0.1; 0.5; 1.5 |].(size) in
  let key = Nx.Rng.key (1000 + seed) in
  let x0 =
    Nx.Rng.normal ~key:(Nx.Rng.fold_in key 7) Nx.float64 [| chains; dim |]
  in
  let s = with_step_size eps (H.init t ~geometry:geometry.g banana x0) in
  let s' = H.step t banana key s in
  let st = s'.stats in
  let n = leapfrogs key ~length:1. ~eps in
  let keys = Nx.Rng.split ~n:chains (Nx.Rng.fold_in key 0) in
  let refs =
    Array.init chains (fun i ->
        reference geometry ~eps ~n keys.(i)
          (floats (whiten geometry (Nx.slice [ Nx.I i ] x0))))
  in
  let some f = Array.exists f refs in
  cover "a chain is rejected"
    (some (fun r -> (not r.accepted) && not r.diverged));
  cover "a chain accepts" (some (fun r -> r.accepted));
  cover "a chain diverges" (some (fun r -> r.diverged));
  cover "no chain diverges" (not (some (fun r -> r.diverged)));
  Array.iteri
    (fun i r ->
      let msg = Printf.sprintf "chain %d" i in
      let at f = Nx.item [ i ] f in
      let x = color geometry (Nx.create Nx.float64 [| dim |] r.z) in
      (* The gradient in x is the whitened one over the scale. *)
      let g = Nx.div (Nx.create Nx.float64 [| dim |] r.g) geometry.s in
      equal ~msg int r.steps (Int32.to_int (at st.n_steps));
      equal ~msg bool r.diverged (at st.diverging);
      equal ~msg bool false (at st.saturated);
      equal ~msg (float 1e-12) r.alpha (at st.acceptance);
      equal ~msg (float 1e-12) r.h0 (at st.energy);
      equal ~msg float_exact eps (at st.step_size);
      equal ~msg (float 1e-10) r.lp (at s'.lp);
      equal ~msg (float 1e-10) r.lp (at st.lp);
      equal ~msg
        (array (float 1e-10))
        (floats x)
        (floats (Nx.slice [ Nx.I i ] s'.position));
      equal ~msg
        (array (float 1e-9))
        (floats g)
        (floats (Nx.slice [ Nx.I i ] s'.grad)))
    refs

(* Invariance. After five transitions of every chain from the banana's exact
   draws, with fixed tuning, [a] and [b - 0.3 a²] keep their normal CDFs within
   the Dvoretzky-Kiefer-Wolfowitz band of level [0.01 / 4], four comparisons
   holding the false alarms at 1%. Given the shared jitters, each transition is
   a kernel of fixed length that leaves the banana invariant, and the chains are
   independent, so their draws are. At 4096 chains the band is 0.032 wide. *)
let invariance_chains = 4096

let band =
  Float.sqrt
    (Float.log (2. /. (0.01 /. 4.)) /. (2. *. float_of_int invariance_chains))

(* [max_deviation xs sd] is the largest distance between the ECDF of [xs] and
   the CDF of a normal of standard deviation [sd]. *)
let max_deviation xs sd =
  let xs = Array.copy xs in
  Array.sort Float.compare xs;
  let n = float_of_int (Array.length xs) in
  let worst = ref 0. in
  Array.iteri
    (fun i x ->
      let f = Nx.item [] (Nx.ndtr (Nx.scalar Nx.float64 (x /. sd))) in
      worst :=
        Float.max !worst
          (Float.max
             (Float.abs (f -. (float_of_int i /. n)))
             (Float.abs (f -. (float_of_int (i + 1) /. n)))))
    xs;
  !worst

let invariant geometry =
  let k = Nx.Rng.key 31 in
  let a =
    Nx.Rng.normal ~key:(Nx.Rng.fold_in k 0) Nx.float64 [| invariance_chains |]
  in
  let z =
    Nx.Rng.normal ~key:(Nx.Rng.fold_in k 1) Nx.float64 [| invariance_chains |]
  in
  let b = Nx.add (Nx.mul_s (Nx.square a) 0.3) (Nx.mul_s z 0.5) in
  let s = ref (H.init t ~geometry banana (Nx.stack ~axis:1 [ a; b ])) in
  for i = 0 to 4 do
    s := H.step t banana (Nx.Rng.fold_in k (10 + i)) !s
  done;
  let x = !s.position in
  let a = Nx.slice [ Nx.A; Nx.I 0 ] x and b = Nx.slice [ Nx.A; Nx.I 1 ] x in
  let b' = Nx.sub b (Nx.mul_s (Nx.square a) 0.3) in
  at_most (float 1e-12) ~than:band (max_deviation (floats a) 1.);
  at_most (float 1e-12) ~than:band (max_deviation (floats b') 0.5)

let step =
  group "step"
    [
      transition;
      (* Length / step = 1e6: the count reaches the cap unless the jitter's
         uniform is below 5e-4, not so on this key. *)
      test "a transition takes at most 1024 steps" (fun () ->
          let s =
            H.init t ~geometry:narrow.g banana (start 2) |> with_step_size 1e-6
          in
          let s' = H.step t banana (Nx.Rng.key 3) s in
          equal (array int32) [| 1024l; 1024l |] (floats s'.stats.n_steps));
      test "a diverging chain is rejected and stays where it was" (fun () ->
          (* Beyond |x| = 1 the density is -inf: a long step from the origin
             leaves the support. *)
          let walled x =
            let r = Nx.sum (Nx.square x) in
            Nx.where (Nx.greater_s r 1.)
              (Nx.scalar Nx.float64 Float.neg_infinity)
              (Nx.mul_s r (-0.5))
          in
          let g =
            Norn.Gaussian.diagonal t Nx.float64
              ~mean:(Nx.zeros Nx.float64 [| dim |])
              ~scale:(Nx.full Nx.float64 [| dim |] 100.)
          in
          let x = Nx.zeros Nx.float64 [| 3; dim |] in
          let s' =
            H.step t walled (Nx.Rng.key 5) (H.init t ~geometry:g walled x)
          in
          equal (array bool) [| true; true; true |] (floats s'.stats.diverging);
          equal (array float_exact) [| 0.; 0.; 0. |]
            (floats s'.stats.acceptance);
          equal (array float_exact) (floats x) (floats s'.position));
      test "a chain's transition does not depend on the chain count" (fun () ->
          let one =
            H.step t banana (Nx.Rng.key 3)
              (H.init t ~geometry:narrow.g banana
                 (Nx.slice [ Nx.R (0, 1); Nx.R (0, dim) ] (start 4)))
          in
          let four =
            H.step t banana (Nx.Rng.key 3)
              (H.init t ~geometry:narrow.g banana (start 4))
          in
          equal (array float_exact) (row0 one.position) (row0 four.position));
      cases
        "a density NaN or +inf at a finite position is refused, naming the \
         chain"
        ~id:Float.to_string [ Float.nan; Float.infinity ] (fun v ->
          (* Chain 2 starts at x0 = 100. Past x0 = 50 the density is [v] off its
             start; the others never come near. *)
          let x =
            Nx.set [ Nx.I 2; Nx.I 0 ] (Nx.scalar Nx.float64 100.) (start 4)
          in
          let x2 = Nx.slice [ Nx.I 2 ] x in
          let lp x =
            let a = Nx.get [ 0 ] x in
            let at_start = Nx.all (Nx.equal x x2) in
            let off =
              Nx.logical_and (Nx.greater_s a 50.) (Nx.logical_not at_start)
            in
            Nx.where off (Nx.full_like a v) (normal x)
          in
          let s = H.init t ~geometry:narrow.g lp x in
          raises
            (Invalid_argument
               (Printf.sprintf
                  "Norn.Hmc.step: the density is %s at chain 2, a finite \
                   position"
                  (if Float.is_nan v then "nan" else "inf")))
            (fun () -> H.step t lp (Nx.Rng.key 3) s));
      (* norn.mli's Gaussian: the elements of every float tensor taken together
         are one vector. *)
      test "a structure moves as its float elements taken together" (fun () ->
          let x = start 4 in
          let split x =
            (Nx.slice [ Nx.A; Nx.R (0, 1) ] x, Nx.slice [ Nx.A; Nx.R (1, 2) ] x)
          in
          let joined (a, b) = Nx.concatenate ~axis:1 [ a; b ] in
          let u = Nx.Ptree.(pair tensor tensor) in
          let lp (a, b) = banana (Nx.concatenate ~axis:0 [ a; b ]) in
          let pair = H.step u lp (Nx.Rng.key 3) (H.init u lp (split x)) in
          let one = H.step t banana (Nx.Rng.key 3) (H.init t banana x) in
          equal (array float_exact) (floats one.position)
            (floats (joined pair.position)));
      prop ~count:20 "a compiled transition is the eager one"
        Gen.(pair bool (int_range 0 9))
        (fun (is_narrow, seed) ->
          Compiled.here ();
          let geometry = if is_narrow then narrow else wide in
          let s = H.init t ~geometry:geometry.g banana (start 4) in
          let sp = H.ptree t in
          let step =
            Rune.jit
              Nx.Ptree.(Nx.Rng.ptree @-> sp @-> returns sp)
              (H.step t banana)
          in
          let k = Nx.Rng.key seed in
          let compiled = step k s in
          let eager = H.step t banana k s in
          (* Fused kernels round otherwise; a decision near its threshold would
             flip, at a rate of about 1e-13 per decision. *)
          equal
            (array (float 1e-9))
            (floats eager.position) (floats compiled.position);
          equal (array int32)
            (Nx.to_array eager.stats.n_steps)
            (Nx.to_array compiled.stats.n_steps));
      test "a narrow geometry's transition leaves the banana invariant"
        (fun () -> invariant narrow.g);
      test "a wide geometry's transition leaves the banana invariant" (fun () ->
          invariant wide.g);
    ]

(* warmup

   An independent normal of standard deviations 10 and 0.1. *)

let scaled x =
  let a = Nx.get [ 0 ] x and b = Nx.get [ 1 ] x in
  Nx.mul_s
    (Nx.add (Nx.square (Nx.div_s a 10.)) (Nx.square (Nx.div_s b 0.1)))
    (-0.5)

(* [warm accept] is 64 chains warmed for a harmonic mean acceptance of
   [accept]. *)
let warm accept =
  let x = Nx.Rng.normal ~key:(Nx.Rng.key 3) Nx.float64 [| 64; dim |] in
  H.warmup t scaled (Nx.Rng.key 4) ~steps:300 (H.init t ~accept scaled x)

let warmed = lazy (warm 0.95)

(* A correlated Gaussian: covariance [[4, 1.8]; [1.8, 1]], correlation 0.9. *)
let precision =
  let det = (4. *. 1.) -. (1.8 *. 1.8) in
  Nx.create Nx.float64 [| 2; 2 |]
    [| 1. /. det; -1.8 /. det; -1.8 /. det; 4. /. det |]

let correlated x = Nx.mul_s (Nx.vdot x (Nx.matmul precision x)) (-0.5)

(* [fitted g v] is [vᵀ Σ⁻¹ v] of the Gaussian [g]: twice its log density's fall
   from its mean to its mean plus [v]. *)
let fitted g v =
  let m = Norn.Gaussian.mean t g in
  let at x = Nx.item [] (Norn.Gaussian.log_density t g x) in
  2. *. (at m -. at (Nx.add m v))

(* [quadratic f] is [f] at three directions. *)
let quadratic f =
  Array.map
    (fun v -> f (Nx.create Nx.float64 [| 2 |] v))
    [| [| 1.; 0. |]; [| 0.; 1. |]; [| 1.; 1. |] |]

(* [harmonic a] is the harmonic mean of the acceptances [a]. *)
let harmonic a =
  float_of_int (Array.length a)
  /. Array.fold_left (fun s x -> s +. (1. /. x)) 0. a

(* [acceptance s] is the mean over 100 draws from [s] of the chains' harmonic
   mean acceptance. *)
let acceptance s =
  let _, _, st = H.sample t scaled (Nx.Rng.key 5) ~draws:100 s in
  let a =
    (st : _ Norn.Draws.t :> (Nx.float64_elt, Nx.host) Norn.Stats.t).acceptance
  in
  let per_draw =
    List.init 100 (fun j -> harmonic (floats (Nx.slice [ Nx.A; Nx.I j ] a)))
  in
  List.fold_left ( +. ) 0. per_draw /. 100.

(* ChEES on a standard normal in 10 dimensions. The flow is a rotation, [x' = x
   cos t + p sin t], and the expected squared change of [|x|²] is [4 d sin² t].
   Over times [t = u T], [u] uniform in (0, 2), its mean [1 - sin 4T / 4T] peaks
   at [4T = tan 4T], [T = 1.1234]. Rounding the step count up lengthens a
   trajectory by half a step on average, so the length plus half a step is near
   the optimum. *)
let chees length =
  let d = 10 in
  let x = Nx.Rng.normal ~key:(Nx.Rng.key 3) Nx.float64 [| 64; d |] in
  let s = H.init t ~accept:0.95 normal x |> with_length length in
  let s = H.warmup t normal (Nx.Rng.key 4) ~steps:300 s in
  Nx.item [] s.length +. (Nx.item [] s.step_size /. 2.)

let warmup =
  group "warmup"
    [
      test "a negative number of steps is refused" (fun () ->
          raises_match (Exn.invalid_arg ~sub:"Norn.Hmc.warmup: steps")
            (fun () ->
              H.warmup t banana (Nx.Rng.key 1) ~steps:(-1)
                (H.init t banana (start 2))));
      test "no steps leave the state" (fun () ->
          let s = H.init t banana (start 2) in
          let s' = H.warmup t banana (Nx.Rng.key 1) ~steps:0 s in
          equal float_exact (Nx.item [] s.step_size) (Nx.item [] s'.step_size);
          equal int32 0l (Nx.item [] s'.draw));
      (* Stan's schedule: no geometry is fitted below 20 steps. At 20 it is
         windows of 3, 15 and 2, the second refitting; on a Gaussian the fit is
         the target's (see below). *)
      test "fewer than 20 steps keep the geometry, 20 refit it" (fun () ->
          let s = H.init t scaled (start 8) in
          let v steps =
            floats
              (Norn.Gaussian.variance t
                 (H.warmup t scaled (Nx.Rng.key 1) ~steps s).geometry)
          in
          equal (array float_exact)
            (floats (Norn.Gaussian.variance t s.geometry))
            (v 19);
          equal (array (float_rel ~rel:1e-9 ~abs:0.)) [| 100.; 0.01 |] (v 20));
      (* On a Gaussian the score is linear in the draws, [-x / σ²], so the
         Fisher fit [sqrt (sd x / sd score)] is σ for any draws, and what
         remains is rounding. The default geometry is off by the spread of the
         chains' gradients. *)
      test "the geometry reaches the target's scale" (fun () ->
          let s = Lazy.force warmed in
          let sd = Nx.sqrt (Norn.Gaussian.variance t s.geometry) in
          Array.iteri
            (fun i sd ->
              at_most (float 1e-12) ~than:1e-9
                (Float.abs (Float.log (sd /. [| 10.; 0.1 |].(i)))))
            (floats sd));
      (* On a Gaussian of precision P the scores are -P (x - μ), so the fit's
         directions, which match the draws' covariance to the scores', give the
         covariance P⁻¹ for any draws. The fit's ridge of 1e-5, against the
         whitened covariance's smallest eigenvalue, near 0.1 at a correlation of
         0.9, moves it by about 1e-4. *)
      test "the directions fit a correlated Gaussian's covariance" (fun () ->
          let x = Nx.Rng.normal ~key:(Nx.Rng.key 3) Nx.float64 [| 16; dim |] in
          let s =
            H.warmup t correlated (Nx.Rng.key 4) ~steps:150
              (H.init t correlated x)
          in
          equal
            (array (float_rel ~rel:1e-3 ~abs:0.))
            (quadratic (fun v ->
                 Nx.item [] (Nx.sum (Nx.mul v (Nx.matmul precision v)))))
            (quadratic (fitted s.geometry)));
      (* Dual averaging aims the chains' harmonic mean acceptance at [s.accept];
         0.95 is away from the default 0.8 and from the step-size search's 0.8.
         Over keys 1 to 40 the mean over 100 draws was 0.950 ± 0.0061 (sd), so
         0.03 lies 4.9 sds out: a rate of about 1e-6. *)
      test "a short warmup meets a harmonic mean target above 0.8" (fun () ->
          equal (float 0.03) 0.95 (acceptance (Lazy.force warmed)));
      (* Over keys 1 to 40 a target of 0.6 accepted 0.845 ± 0.028 (sd): 0.6 lies
         8.7 sds below. *)
      test "a short warmup overshoots a target below 0.8" (fun () ->
          greater float_exact ~than:0.6 (acceptance (warm 0.6)));
      (* Chain 0 starts in a pocket of radius 0.1 where the density is finite,
         -inf around it: only a short step moves it. *)
      test "a chain that never accepts shrinks the step until every chain moves"
        (fun () ->
          let pocket = Nx.create Nx.float64 [| dim |] [| 5.; 5. |] in
          let lp x =
            let a = Nx.get [ 0 ] x in
            let inside =
              Nx.less_s (Nx.sum (Nx.square (Nx.sub x pocket))) 0.01
            in
            let open_ = Nx.less_s a 2. in
            Nx.where
              (Nx.logical_or inside open_)
              (normal x)
              (Nx.full_like a Float.neg_infinity)
          in
          let x = Nx.set [ Nx.I 0 ] pocket (start 4) in
          let s = H.warmup t lp (Nx.Rng.key 6) ~steps:30 (H.init t lp x) in
          let _, _, st = H.sample t lp (Nx.Rng.key 7) ~draws:20 s in
          let a =
            (st : _ Norn.Draws.t :> (Nx.float64_elt, Nx.host) Norn.Stats.t)
              .acceptance
          in
          greater float_exact ~than:0.
            (Nx.item [] (Nx.mean (Nx.slice [ Nx.I 0 ] a))));
      (* Warmup starts the length at its first step size, below the criterion's
         first maximum, and climbs to it; a start above, as at a state's length
         of 10, settled at a later maximum, at the next roots of [4T = tan 4T]
         (T = 2.73, ...). The criterion is flat near its optimum, falling about
         10% at ±25%, so the iterates wander there: over keys 1 to 40 the length
         plus half a step reached 1.234 ± 0.047 (sd), and 30% above 1.1234 lies
         4.8 sds out, a rate of about 8e-7. *)
      test "the length climbs to ChEES's first maximum from any state's length"
        (fun () -> equal (float_rel ~rel:0.3 ~abs:0.) 1.1234 (chees 10.));
      (* With one key for warmup and sampling, the first draw takes the key
         after warmup's last: no two transitions share one. *)
      test "warmup takes the run's first keys and sampling continues" (fun () ->
          let k = Nx.Rng.key 1 in
          let s = H.init t scaled (Nx.ones Nx.float64 [| 2; 2 |]) in
          let w = H.warmup t scaled k ~steps:10 s in
          equal int32 10l (Nx.item [] w.draw);
          let _, d, _ = H.sample t scaled k ~draws:1 w in
          let next = H.step t scaled (Nx.Rng.fold_in k 10) w in
          equal (array float_exact) (floats next.position) (draws d));
    ]

(* sample *)

module M = Norn_model
module R = Recovery

(* [recovered ()] asserts the recovery law on HMC's draws of posteriordb's dogs:
   64 chains in superchains of eight, 150 warmup transitions, then 100. At 50
   draws keys 14 and 34 of 1 to 40 gave a finding (R-hat 1.012, an E-BFMI of
   0.24), and after 50 warmup transitions keys 29 and 34 did (R-hat 1.015);
   after 100, then 100 draws, none did. *)
let recovered () =
  match R.posterior "dogs-dogs" with
  | Posteriordb.Posterior p as post ->
      let m = p.model in
      let u = M.coords m and lp = M.log_density m p.y in
      let s = H.init u lp (M.init m p.y ~chains:64 R.key) in
      let s = H.warmup u lp R.key ~steps:150 s in
      let _, d, stats = H.sample u lp R.key ~draws:100 s in
      R.chains post ~superchains:8 ~stats
        (Norn.Draws.map u Posteriordb.latent (M.constrain m) d)

let sample =
  group "sample"
    [
      test "fewer than one draw is refused" (fun () ->
          raises_match (Exn.invalid_arg ~sub:"Norn.Hmc.sample: draws")
            (fun () ->
              H.sample t banana (Nx.Rng.key 1) ~draws:0
                (H.init t banana (start 2))));
      test "a draws then b draws are a + b draws" (fun () ->
          let s = H.init t ~geometry:narrow.g banana (start 2) in
          let _, ab, _ = H.sample t banana (Nx.Rng.key 8) ~draws:5 s in
          let s', a, _ = H.sample t banana (Nx.Rng.key 8) ~draws:2 s in
          let _, b, _ = H.sample t banana (Nx.Rng.key 8) ~draws:3 s' in
          equal (array float_exact) (draws ab) (draws (Norn.Draws.append t a b)));
      test "draws recover the dogs posterior" recovered;
    ]

let () = exit (run "Norn.Hmc" [ init; step; warmup; sample ])
