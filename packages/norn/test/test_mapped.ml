(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Many problems are a map over whole runs. Three problems, each a normal
   likelihood of mean [mu] under a normal prior of scale 3, so a posterior of
   mean [0.9 mu], are lanes of a map over their data, keys and starts. For each
   sampler, lane [i]'s first transition is problem [i]'s lone one, but for how
   float reductions associate at the two shapes, and each lane of whole runs
   compiled has its own problem's posterior mean. The means lie at least 2
   apart and the bound is 0.4, so a lane that read another's data fails. *)

open Windtrap

let t = Nx.Ptree.tensor
let dim = 2

let mus =
  Nx.create Nx.float64 [| 3; dim |] [| 0.; 0.; 2.; -1.; -3.; 1. |]

let prior x = Nx.mul_s (Nx.sum (Nx.square x)) (-0.5 /. 9.)
let likelihood mu x = Nx.mul_s (Nx.sum (Nx.square (Nx.sub x mu))) (-0.5)
let lp mu x = Nx.add (prior x) (likelihood mu x)

(* A problem is its data, a key and [n] prior draws to start from. *)
type problem =
  Nx.host Nx.float64_t * Nx.host Nx.Rng.key * Nx.host Nx.float64_t

let problem_ptree = Nx.Ptree.(triple tensor Nx.Rng.ptree tensor)

let problems n : problem =
  ( mus,
    Nx.Rng.split_batch ~n:3 (Nx.Rng.key 61),
    Nx.mul_s (Nx.Rng.normal ~key:(Nx.Rng.key 62) Nx.float64 [| 3; n; dim |]) 3.
  )

let lane i ((mu, k, x) : problem) : problem =
  let at t = Nx.get [ i ] t in
  (at mu, Nx.Ptree.map Nx.Rng.ptree (fun _ t -> at t) k, at x)

(* A sampler's row of the table: [n] starts, its first transition's
   positions, and a whole run's posterior mean. *)
type sampler = {
  name : string;
  n : int;
  first : problem -> Nx.host Nx.float64_t;
  mean : problem -> Nx.host Nx.float64_t;
}

let draws_mean (d : Nx.host Nx.float64_t Norn.Draws.t) =
  Nx.mean ~axes:[ 0; 1 ] (d :> Nx.host Nx.float64_t)
let estimate z = fst (Norn.Evidence.expectation t (fun x -> x) z)

let samplers =
  [
    {
      name = "Nuts";
      n = 4;
      first =
        (fun (mu, k, x) ->
          (Norn.Nuts.step t (lp mu) k (Norn.Nuts.init t (lp mu) x)).position);
      mean =
        (fun (mu, k, x) ->
          let s = Norn.Nuts.init t (lp mu) x in
          let s =
            Norn.Nuts.warmup t (lp mu) (Nx.Rng.fold_in k 0) ~steps:200 s
          in
          let _, d, _ =
            Norn.Nuts.sample t (lp mu) (Nx.Rng.fold_in k 1) ~draws:200 s
          in
          draws_mean d);
    };
    {
      name = "Hmc";
      n = 4;
      first =
        (fun (mu, k, x) ->
          (Norn.Hmc.step t (lp mu) k (Norn.Hmc.init t (lp mu) x)).position);
      mean =
        (fun (mu, k, x) ->
          let s = Norn.Hmc.init t (lp mu) x in
          let s =
            Norn.Hmc.warmup t (lp mu) (Nx.Rng.fold_in k 0) ~steps:200 s
          in
          let _, d, _ =
            Norn.Hmc.sample t (lp mu) (Nx.Rng.fold_in k 1) ~draws:200 s
          in
          draws_mean d);
    };
    {
      name = "Ensemble";
      n = 8;
      first =
        (fun (mu, k, x) ->
          (Norn.Ensemble.step t (lp mu) k (Norn.Ensemble.init t (lp mu) x))
            .position);
      mean =
        (fun (mu, k, x) ->
          let s = Norn.Ensemble.init t (lp mu) x in
          let s =
            Norn.Ensemble.warmup t (lp mu) (Nx.Rng.fold_in k 0) ~steps:200 s
          in
          let _, d, _ =
            Norn.Ensemble.sample t (lp mu) (Nx.Rng.fold_in k 1) ~draws:500 s
          in
          draws_mean d);
    };
    {
      name = "Smc";
      n = 200;
      first =
        (fun (mu, k, x) ->
          let likelihood = likelihood mu in
          (Norn.Smc.step t ~prior ~likelihood k
             (Norn.Smc.init t ~prior ~likelihood x))
            .particles);
      mean =
        (fun (mu, k, x) ->
          estimate
            (Norn.Smc.run t ~budget:100 ~prior ~likelihood:(likelihood mu) k
               x));
    };
    {
      name = "Nested";
      n = 60;
      first =
        (fun (mu, k, x) ->
          let likelihood = likelihood mu in
          (Norn.Nested.step t ~prior ~likelihood k
             (Norn.Nested.init t ~budget:1 ~prior ~likelihood x))
            .live);
      mean =
        (fun (mu, k, x) ->
          estimate
            (Norn.Nested.run t ~budget:100 ~prior ~likelihood:(likelihood mu) k
               x));
    };
    (* A fit has no transitions: its first is its whole run. *)
    {
      name = "Pathfinder";
      n = 4;
      first =
        (fun (mu, k, x) ->
          Norn.Gaussian.mean t
            (Norn.Gaussian.pathfinder t ~steps:10 (lp mu) k x).gaussian);
      mean =
        (fun (mu, k, x) ->
          let fit = Norn.Gaussian.pathfinder t ~steps:10 (lp mu) k x in
          Nx.mean ~axes:[ 0 ] (Norn.Gaussian.mean t fit.gaussian));
    };
  ]

let mapped s =
  test s.name (fun () ->
      let p = problems s.n in
      let over f = Rune.vmap Nx.Ptree.(problem_ptree @-> returns tensor) f in
      let firsts = over s.first p in
      let _, _, starts = p in
      (* A transition that moved no lane would match whatever the map did. *)
      not_equal ~msg:"the first transition moves" (array float_exact)
        (Nx.to_array starts) (Nx.to_array firsts);
      for i = 0 to 2 do
        equal
          ~msg:(Printf.sprintf "lane %d's first transition" i)
          (array (float_rel ~rel:1e-5 ~abs:1e-12))
          (Nx.to_array (s.first (lane i p)))
          (Nx.to_array (Nx.get [ i ] firsts))
      done;
      Compiled.here ();
      let sm = Nx.Ptree.(problem_ptree @-> returns tensor) in
      let means = Rune.jit sm (over s.mean) p in
      for i = 0 to 2 do
        equal
          ~msg:(Printf.sprintf "lane %d's mean" i)
          (array (float 0.4))
          (Nx.to_array (Nx.mul_s (Nx.get [ i ] mus) 0.9))
          (Nx.to_array (Nx.get [ i ] means))
      done)

let () =
  exit
    (run "Norn over problems"
       [ group "a map over runs" (List.map mapped samplers) ])
