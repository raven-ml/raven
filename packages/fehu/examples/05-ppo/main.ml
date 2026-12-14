(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* PPO on CartPole, with a whole iteration as one compiled call, and the
   template for on-policy methods.

   One compiled call is an iteration. 64 lanes roll out 128 steps, and
   each row's λ-return G (γ = 0.99, λ = 0.95) is computed from its own next
   value. The policy is then fit to the advantages G − v and the value to
   G, for 4 epochs of 32 shuffled minibatches of 256 rows, 128 updates in
   all, with the step size annealed linearly to 0 over the run. The lanes
   carry over to the next iteration.

   Each row's next value is v([next_observation]), computed in the rollout
   before any restart, so a row the limit cut bootstraps from its cut state
   wherever it falls, and a terminated row reads no next value
   (Fehu.Return's preamble). The values come from the rollout, outside
   Rune.grad, so the fit holds them fixed. Lanes carried into the next
   iteration continue their episodes with the keys one longer rollout
   would use (the Keys section of Fehu.Lane).

   Schulman et al., 2017, with generalised advantage estimation (Schulman
   et al., 2016).

   It succeeds when the mean first-episode score of 32 lanes just started
   reaches 475 within 100 iterations, measured every 5, from key 0, and
   exits 1 otherwise. *)

open Kaun

let env = Fehu_envs.Cart_pole.env
let gamma = 0.99
let lambda = 0.95
let lanes = 64
let horizon = 128
let limit = 500
let epochs = 4
let minibatches = 32
let clip = 0.2
let iterations = 100

(* The step size falls linearly to 0 over the run. *)
let lr =
  Vega.Schedule.linear ~init_value:3e-4 ~end_value:0.
    ~steps:(iterations * epochs * minibatches)

module Agent = struct
  type ('a, 'd) t = {
    pi1 : ('a, 'd) Linear.t;
    pi2 : ('a, 'd) Linear.t;
    v1 : ('a, 'd) Linear.t;
    v2 : ('a, 'd) Linear.t;
  }

  let walk c t =
    let open Nx.Ptree.Walk in
    let pi1 = field c "pi1" Linear.walk t.pi1 in
    let pi2 = field c "pi2" Linear.walk t.pi2 in
    let v1 = field c "v1" Linear.walk t.v1 in
    let v2 = field c "v2" Linear.walk t.v2 in
    { pi1; pi2; v1; v2 }

  let init key =
    let k i = Nx.Rng.fold_in key i in
    {
      pi1 = Linear.init ~key:(k 0) ~inputs:4 ~outputs:64;
      pi2 =
        (* A near-uniform first policy. *)
        (let l = Linear.init ~key:(k 1) ~inputs:64 ~outputs:2 in
         { l with w = Nx.mul_s l.w 0.01 });
      v1 = Linear.init ~key:(k 2) ~inputs:4 ~outputs:64;
      v2 = Linear.init ~key:(k 3) ~inputs:64 ~outputs:1;
    }

  let logits p o = Linear.apply p.pi2 (Nx.tanh (Linear.apply p.pi1 o))
  let dist p o = Norn.Dist.categorical ~logits:(logits p o)

  let value p o =
    Nx.squeeze ~axes:[ -1 ] (Linear.apply p.v2 (Nx.tanh (Linear.apply p.v1 o)))
end

let agent = Nx.Ptree.instantiate (module Agent)
let opt = Vega.adam_ptree agent
let lane = Fehu.Lane.ptree env
let tr = Fehu.Transition.ptree Nx.Ptree.tensor Nx.Ptree.tensor
let out = Nx.Ptree.(pair tr (triple tensor tensor tensor))

(* A step and what the update needs of it: log π(a), v(s), v(s'). *)
let act p l =
  let d = Agent.dist p (Fehu.Lane.observation l) in
  let a = Norn.Dist.sample (Fehu.Lane.policy_key l) d in
  let l, t = Fehu.Lane.step env l a in
  ( l,
    ( t,
      ( Norn.Dist.factors d a,
        Agent.value p t.observation,
        Agent.value p t.next_observation ) ) )

let rollout p ls =
  Rune.scan lane Nx.Ptree.tensor out
    (fun ls _ -> Rune.vmap Nx.Ptree.(lane @-> returns (pair lane out)) (act p) ls)
    ~init:ls
    (Nx.zeros Nx.float32 [| horizon; 0 |])

(* The fit's rows, flat: observation, action, log π_old, advantage, return. *)
let batch = Nx.Ptree.(pair (pair tensor tensor) (triple tensor tensor tensor))

(* The clipped surrogate, the value's fit and an entropy bonus. [logp_old],
   [adv] and [ret] come from the rollout, outside Rune.grad, so they are
   constants of the loss and need no Rune.detach (Fehu.Return's
   preamble). *)
let loss p ((o, a), (logp_old, adv, ret)) =
  let adv =
    Nx.div (Nx.sub adv (Nx.mean adv)) (Nx.add_s (Nx.std adv) 1e-8)
  in
  let ratio = Nx.exp (Nx.sub (Norn.Dist.factors (Agent.dist p o) a) logp_old) in
  let surrogate =
    Nx.minimum (Nx.mul ratio adv)
      (Nx.mul (Nx.minimum_s (Nx.maximum_s ratio (1. -. clip)) (1. +. clip)) adv)
  in
  let value = Nx.mean (Nx.square (Nx.sub (Agent.value p o) ret)) in
  let logp = Nx.log_softmax (Agent.logits p o) in
  let entropy = Nx.neg (Nx.mean (Nx.sum ~axes:[ -1 ] (Nx.mul (Nx.exp logp) logp))) in
  Nx.sub
    (Nx.add (Nx.neg (Nx.mean surrogate)) (Nx.mul_s value 0.5))
    (Nx.mul_s entropy 0.01)

let fit key p o rows =
  let n = lanes * horizon in
  let size = n / minibatches in
  let shuffled i =
    let perm = Nx.Rng.permutation_at (Nx.Rng.placement key) ~key:(Nx.Rng.fold_in key i) n in
    Nx.reshape [| minibatches; size |] perm
  in
  let order = Nx.concatenate ~axis:0 (List.init epochs shuffled) in
  let state = Nx.Ptree.pair agent opt in
  fst
    (Rune.scan state Nx.Ptree.tensor Nx.Ptree.unit
       (fun (p, o) idx ->
         let mb = Nx.Ptree.map batch (fun _ x -> Nx.take ~axis:0 idx x) rows in
         let grads = Rune.grad agent (fun p -> loss p mb) p in
         (Vega.adam_step agent ~lr o ~params:p ~grads, ()))
       ~init:(p, o) order)

let flat x = Nx.reshape (Array.append [| lanes * horizon |] (Array.sub (Nx.shape x) 2 (Nx.ndim x - 2))) x

let iteration =
  Rune.jit
    Nx.Ptree.(Nx.Rng.ptree @-> agent @-> opt @-> lane @-> returns (triple agent opt lane))
    (fun key p o ls ->
      let ls, (t, (logp, value, next_value)) = rollout p ls in
      let g =
        Fehu.Return.lambda ~gamma ~lambda ~reward:t.reward ~discount:t.discount
          ~last:t.last ~next_value
      in
      let rows =
        ((flat t.observation, flat t.action), (flat logp, flat (Nx.sub g value), flat g))
      in
      let p, o = fit key p o rows in
      (p, o, ls))

let start n key =
  Rune.vmap
    Nx.Ptree.(Nx.Rng.ptree @-> returns lane)
    (Fehu.Lane.start ~limit env)
    (Nx.Rng.split_batch ~n key)

let evaluate =
  Rune.jit
    Nx.Ptree.(agent @-> Nx.Rng.ptree @-> returns tensor)
    (fun p key ->
      let _, (t, _) =
        Rune.scan lane Nx.Ptree.tensor out
          (fun ls _ -> Rune.vmap Nx.Ptree.(lane @-> returns (pair lane out)) (act p) ls)
          ~init:(start 32 key)
          (Nx.zeros Nx.float32 [| limit; 0 |])
      in
      let score, _ =
        Fehu.Lane.first_episodes ~limit ~last:t.last ~score:t.score ~length:t.length
      in
      Nx.mean score)

let () =
  let key = Nx.Rng.key 0 in
  let p = Agent.init (Nx.Rng.fold_in key 0) in
  let rec go i p o ls =
    if i > iterations then begin
      Printf.eprintf "05-ppo: no mean score of 475 in %d iterations\n" iterations;
      exit 1
    end
    else
      let p, o, ls = iteration (Nx.Rng.fold_in key (1000 + i)) p o ls in
      if i mod 5 <> 0 then go (i + 1) p o ls
      else
        let score = Nx.item [] (evaluate p (Nx.Rng.fold_in key (2000 + i))) in
        Printf.printf "iteration %3d: mean score %5.1f\n%!" i score;
        if score < 475. then go (i + 1) p o ls
  in
  go 1 p (Vega.adam_init agent p) (start lanes (Nx.Rng.fold_in key 1))
